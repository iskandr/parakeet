"""Comprehensive semantic-hull rejection & early target-verifier tests.

Verifies two guarantees across the compiler:
1. Out-of-hull Python constructs fail crisply at compile time with an informative
   CompileError (UnsupportedError, TypeInferenceError, StaticValueError) or
   TypeError - never an InternalError and never silent wrong output.
2. Target-specific GPU incompatibilities (Metal float64, unsupported Metal libm
   ops, Metal buffer limits, dynamic heap allocations / buffer rebinding /
   host-only runtime calls / unsupported atomics inside GPU ParLoops) are caught
   early by ``verify_target_hull`` right after lowering, BEFORE backend codegen
   runs, and explicit ``backend="cuda"`` / ``"metal"`` fails fast by default
   (while ``backend="auto"`` runs on CPU and ``device_fallback="warn"|"silent"``
   opts into CPU fallback).
"""

from __future__ import annotations

import dataclasses
import io
import os
import subprocess
import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import cfamily, metal
from parakeet.errors import (
  BackendUnavailable,
  CompileError,
  InternalError,
  SourceLocation,
  StaticValueError,
  TypeInferenceError,
  UnsupportedError,
)
from parakeet.ndtypes import BufType, Float32, Float64, Int64
from parakeet.syntax import ir
from parakeet.target import TargetProfile
from parakeet.transforms.verify import (
  _METAL_MAX_BUFFERS,
  _METAL_UNSUPPORTED_MATH,
  TargetHullViolation,
  check_target_hull,
  verify_target_hull,
)


# ---------------------------------------------------------------------------
# Module-level helpers for frontend rejection cases (real source file needed)
# ---------------------------------------------------------------------------

_GLOBAL_LIST = [1, 2, 3]
_GLOBAL_DICT = {"a": 1.0}


class _PlainBox:
  def __init__(self, val):
    self.val = val


@dataclasses.dataclass(frozen=True)
class _FrozenPoint:
  x: float
  y: float


_GLOBAL_BOX = _PlainBox(1.0)


def _fn_print(x):
  print(x)
  return x


def _fn_open(x):
  f = open("/dev/null")
  return f


def _fn_host_callback(x):
  return os.getpid() + x


def _fn_eval(x):
  return eval("1 + 2") + x


def _fn_exec(x):
  exec("y = 1")
  return x


def _fn_setattr(x):
  setattr(x, "foo", 1)
  return x


def _fn_globals(x):
  return globals()


def _fn_locals(x):
  return locals()


def _fn_global_stmt(x):
  global _GLOBAL_DICT
  _GLOBAL_DICT = {"a": 2.0}
  return x


def _fn_global_dict_mutate(x):
  _GLOBAL_DICT["b"] = 2.0
  return x


def _fn_global_obj_mutate(x):
  _GLOBAL_BOX.val = 2.0
  return x


def _fn_global_list_append(x):
  _GLOBAL_LIST.append(4)
  return x


def _fn_nonlocal_stmt(x):
  acc = 1.0

  def bump():
    nonlocal acc
    acc = 2.0

  bump()
  return x + acc


def _fn_generator(x):
  for i in range(len(x)):
    yield x[i]


def _fn_yield_from(x):
  yield from range(len(x))


async def _fn_async(x):
  return x


def _fn_try_except(x):
  try:
    return x[0]
  except IndexError:
    return 0.0


def _fn_with_stmt(x):
  with x:
    return x


def _fn_import_stmt(x):
  import math as _m

  return _m.sin(x)


def _fn_class_stmt(x):
  class Inner:
    pass

  return x


def _fn_direct_recursion(n):
  if n <= 0:
    return 0
  return n + _fn_direct_recursion(n - 1)


def _fn_mutual_a(n):
  if n <= 0:
    return 0
  return _fn_mutual_b(n - 1)


def _fn_mutual_b(n):
  if n <= 0:
    return 1
  return _fn_mutual_a(n - 1)


def _fn_float_dict(x):
  d = {1.5: 2.0}
  return x + d[1.5]


def _fn_dynamic_dict_key(i):
  d = {"a": 1.0, "b": 2.0}
  return d[i]


def _fn_hetero_list_runtime_index(x):
  items = [1, "two"]
  return items[int(x[0])]


def _fn_branch_array_vs_none(flag, x):
  if flag:
    out = x
  else:
    out = None
  return out


def _fn_branch_rank_mismatch(flag, x, y):
  if flag:
    out = x
  else:
    out = y
  return out


def _fn_runtime_axis(x):
  ax = int(x[0])
  return np.sum(x, axis=ax)


def _fn_frozen_assign(p):
  p.x = 2.0
  return p


def _fn_identity(x):
  return x


# ---------------------------------------------------------------------------
# 1. Frontend & boundary semantic-hull rejection matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  ("fn", "args", "exc_type"),
  [
    (_fn_print, (np.ones(4),), UnsupportedError),
    (_fn_open, (np.ones(4),), UnsupportedError),
    (_fn_host_callback, (np.ones(4),), UnsupportedError),
    (_fn_eval, (np.ones(4),), UnsupportedError),
    (_fn_exec, (np.ones(4),), UnsupportedError),
    (_fn_setattr, (np.ones(4),), UnsupportedError),
    (_fn_globals, (np.ones(4),), UnsupportedError),
    (_fn_locals, (np.ones(4),), UnsupportedError),
    (_fn_global_stmt, (np.ones(4),), UnsupportedError),
    (_fn_global_dict_mutate, (np.ones(4),), UnsupportedError),
    (_fn_global_obj_mutate, (np.ones(4),), UnsupportedError),
    (_fn_global_list_append, (np.ones(4),), CompileError),
    (_fn_nonlocal_stmt, (np.ones(4),), UnsupportedError),
    (_fn_generator, (np.ones(4),), UnsupportedError),
    (_fn_yield_from, (np.ones(4),), UnsupportedError),
    (_fn_async, (np.ones(4),), UnsupportedError),
    (_fn_try_except, (np.ones(4),), UnsupportedError),
    (_fn_with_stmt, (np.ones(4),), UnsupportedError),
    (_fn_import_stmt, (np.ones(4),), UnsupportedError),
    (_fn_class_stmt, (np.ones(4),), UnsupportedError),
    (_fn_direct_recursion, (5,), UnsupportedError),
    (_fn_mutual_a, (5,), UnsupportedError),
    (_fn_float_dict, (np.ones(4),), UnsupportedError),
    (_fn_dynamic_dict_key, (0,), StaticValueError),
    (_fn_hetero_list_runtime_index, (np.zeros(4, dtype=np.int64),), CompileError),
    (_fn_branch_array_vs_none, (True, np.ones(4)), CompileError),
    (_fn_branch_rank_mismatch, (True, np.ones(4), np.ones((2, 2))), CompileError),
    (_fn_runtime_axis, (np.zeros(4),), StaticValueError),
    (_fn_frozen_assign, (_FrozenPoint(1.0, 2.0),), TypeInferenceError),
  ],
)
def test_frontend_out_of_hull_rejections(fn, args, exc_type):
  """Every out-of-hull Python construct must fail crisply with a CompileError (never InternalError)."""
  with pytest.raises(exc_type) as info:
    par.jit(fn, backend="c")(*args)
  assert not isinstance(info.value, InternalError)
  assert str(info.value).strip()


def test_global_mutation_does_not_silently_corrupt_host_state():
  """Rejected global dict / object mutations must leave host Python state untouched."""
  before_dict = dict(_GLOBAL_DICT)
  before_box = _GLOBAL_BOX.val
  with pytest.raises(UnsupportedError, match="global or captured"):
    par.jit(_fn_global_dict_mutate, backend="c")(np.ones(4))
  with pytest.raises(UnsupportedError, match="global or captured"):
    par.jit(_fn_global_obj_mutate, backend="c")(np.ones(4))
  assert _GLOBAL_DICT == before_dict
  assert _GLOBAL_BOX.val == before_box


def test_captured_closure_mutation_rejected():
  """Mutating a captured closure dict or object inside @jit must fail rather than shadow silently."""
  captured_dict = {"a": 1.0}
  captured_box = _PlainBox(1.0)

  def mut_dict(x):
    captured_dict["b"] = 2.0
    return x

  def mut_box(x):
    captured_box.val = 2.0
    return x

  with pytest.raises(UnsupportedError, match="global or captured"):
    par.jit(mut_dict, backend="c")(np.ones(4))
  with pytest.raises(UnsupportedError, match="global or captured"):
    par.jit(mut_box, backend="c")(np.ones(4))
  assert captured_dict == {"a": 1.0}
  assert captured_box.val == 1.0


def test_boundary_invalid_input_types_rejected():
  """Unsupported boundary inputs (object arrays, masked arrays, cyclic graphs, IO objects, bigints)."""
  f = par.jit(_fn_identity, backend="c")

  # Object-dtype NumPy array
  with pytest.raises(TypeError, match="object arrays"):
    f(np.array([1, "a"], dtype=object))

  # NumPy masked array
  with pytest.raises(TypeError, match="masked arrays"):
    f(np.ma.array([1.0, 2.0], mask=[False, True]))

  # Unicode string NumPy array
  with pytest.raises(TypeError, match="dtype"):
    f(np.array(["abc", "def"]))

  # Cyclic Python object graph
  cyc = _PlainBox(None)
  cyc.val = cyc
  with pytest.raises(TypeError, match="cyclic"):
    f(cyc)

  # Arbitrary opaque host object (IO stream)
  with pytest.raises(TypeError):
    f(io.StringIO("hello"))

  # Integer overflowing 64 bits
  with pytest.raises(TypeError, match="64 bits"):
    f(1 << 100)


# ---------------------------------------------------------------------------
# 2. Target semantic-hull verifier invariants & direct unit tests
# ---------------------------------------------------------------------------


def test_metal_hull_tables_match_backend_emitters():
  """Guard against drift between verify_target_hull and Metal/CUDA emitter tables."""
  assert _METAL_UNSUPPORTED_MATH == frozenset(set(cfamily._C_MATH) - set(metal._MATH))
  assert _METAL_MAX_BUFFERS == metal.MetalPlanner.max_buffers


def test_default_device_fallback_is_error():
  """Explicit GPU backends fail fast by default (unless overridden via PARAKEET_DEVICE_FALLBACK)."""
  if "PARAKEET_DEVICE_FALLBACK" not in os.environ:
    assert par.config.device_fallback == "error"


def _make_simple_parloop(
  body: list[ir.Stmt],
  params: list[ir.Var],
  *,
  loc: SourceLocation | None = None,
) -> ir.Function:
  n = ir.Var("n", Int64)
  chunk, start, stop = ir.Var("chunk", Int64), ir.Var("start", Int64), ir.Var("stop", Int64)
  loop = ir.ParLoop(
    total=n,
    nchunks=ir.Const(16, Int64),
    chunk=chunk,
    start=start,
    stop=stop,
    body=body,
    scope=ir.Scope("par"),
    loc=loc,
  )
  return ir.Function(name="hull_test", params=[n, *params], body=[loop], results=[], scope=ir.Scope("fn"))


def _metal_target() -> TargetProfile:
  return TargetProfile.for_device("metal", 256 * 1024)


def _cuda_target() -> TargetProfile:
  return TargetProfile.for_device("cuda", 256 * 1024)


def _cpu_target() -> TargetProfile:
  return TargetProfile.for_device(None, 256 * 1024)


def test_target_hull_cpu_accepts_all_lowered_ir():
  """CPU targets accept float64, libm ops, and per-iteration heap allocations."""
  buf = ir.Var("x", BufType(Float64))
  tmp = ir.Var("tmp", BufType(Float64))
  i = ir.Var("i", Int64)
  body = [
    ir.Alloc(tmp, ir.Const(8, Int64), stack=False),
    ir.Store(buf, i, ir.Prim("lgamma", (ir.Load(buf, i),), Float64)),
    ir.Release(tmp),
  ]
  fn = _make_simple_parloop(body, [buf])
  assert check_target_hull(fn, _cpu_target()) == []
  assert verify_target_hull(fn, _cpu_target(), fallback="error") == []


def test_target_hull_metal_rejects_float64_and_formats_location():
  """Metal rejects float64 in GPU ParLoops with source location and remediation hint."""
  buf = ir.Var("x", BufType(Float64))
  loc = SourceLocation(filename=__file__, lineno=1, col=0, function="demo_f64")
  i = ir.Var("i", Int64)
  fn = _make_simple_parloop([ir.Store(buf, i, ir.Load(buf, i))], [buf], loc=loc)

  violations = check_target_hull(fn, _metal_target())
  assert len(violations) == 1
  v = violations[0]
  assert isinstance(v, TargetHullViolation)
  assert v.target == "Metal"
  assert v.construct == "float64"
  assert v.location == loc
  assert "float32" in (v.hint or "")

  with pytest.raises(BackendUnavailable, match=r"float64.*Apple GPUs"):
    verify_target_hull(fn, _metal_target(), fallback="error")

  # Under warn/silent, verify_target_hull reports violations without raising
  assert verify_target_hull(fn, _metal_target(), fallback="warn") == violations
  assert verify_target_hull(fn, _metal_target(), fallback="silent") == violations

  # CUDA supports float64 cleanly
  assert check_target_hull(fn, _cuda_target()) == []


@pytest.mark.parametrize("math_op", sorted(_METAL_UNSUPPORTED_MATH))
def test_target_hull_metal_rejects_unsupported_math_ops(math_op):
  """Metal rejects erfc/lgamma/tgamma while CUDA accepts them."""
  buf = ir.Var("x", BufType(Float32))
  i = ir.Var("i", Int64)
  fn = _make_simple_parloop([ir.Store(buf, i, ir.Prim(math_op, (ir.Load(buf, i),), Float32))], [buf])

  mv = check_target_hull(fn, _metal_target())
  assert any(v.construct == f"math:{math_op}" for v in mv)
  with pytest.raises(BackendUnavailable, match=math_op):
    verify_target_hull(fn, _metal_target(), fallback="error")

  assert check_target_hull(fn, _cuda_target()) == []


def test_target_hull_gpu_rejects_heap_alloc_refcount_buf_select_and_impure_rtcall():
  """Both Metal and CUDA reject heap Alloc, Incref, BufType Assign, nested ParLoop, and impure RtCall."""
  buf_a = ir.Var("a", BufType(Float32))
  buf_b = ir.Var("b", BufType(Float32))
  tmp = ir.Var("tmp", BufType(Float32))
  sel = ir.Var("sel", BufType(Float32))
  i = ir.Var("i", Int64)

  # 1. Non-stack heap Alloc
  fn_alloc = _make_simple_parloop([ir.Alloc(tmp, ir.Var("n", Int64), stack=False)], [buf_a])
  for tgt in (_metal_target(), _cuda_target()):
    assert any(v.construct == "device_alloc" for v in check_target_hull(fn_alloc, tgt))
    with pytest.raises(BackendUnavailable, match="temporary arrays"):
      verify_target_hull(fn_alloc, tgt, fallback="error")

  # 2. Small bounded stack Alloc IS allowed on both Metal and CUDA
  fn_stack = _make_simple_parloop(
    [ir.Alloc(tmp, ir.Const(16, Int64), stack=True), ir.Store(tmp, ir.Const(0, Int64), ir.Const(1.0, Float32))],
    [buf_a],
  )
  assert check_target_hull(fn_stack, _metal_target()) == []
  assert check_target_hull(fn_stack, _cuda_target()) == []

  # 3. Runtime buffer selection (Assign to BufType)
  fn_sel = _make_simple_parloop([ir.Assign(sel, buf_a), ir.Store(sel, i, ir.Load(buf_b, i))], [buf_a, buf_b])
  for tgt in (_metal_target(), _cuda_target()):
    assert any(v.construct == "device_buf_select" for v in check_target_hull(fn_sel, tgt))

  # 4. Incref inside GPU ParLoop
  fn_inc = _make_simple_parloop([ir.Incref(buf_a)], [buf_a])
  for tgt in (_metal_target(), _cuda_target()):
    assert any(v.construct == "device_refcount" for v in check_target_hull(fn_inc, tgt))

  # 5. Impure host-only RtCall
  fn_rt = _make_simple_parloop(
    [ir.Assign(ir.Var("r", Int64), ir.RtCall("host_blas_dgemm", (), Int64, pure=False))],
    [buf_a],
  )
  for tgt in (_metal_target(), _cuda_target()):
    assert any(v.construct == "rtcall:host_blas_dgemm" for v in check_target_hull(fn_rt, tgt))

  # 6. Nested multi-chunk ParLoop
  inner = ir.ParLoop(
    total=ir.Const(64, Int64),
    nchunks=ir.Const(4, Int64),
    chunk=ir.Var("c2", Int64),
    start=ir.Var("s2", Int64),
    stop=ir.Var("e2", Int64),
    body=[],
    scope=ir.Scope("par2"),
  )
  fn_nested = _make_simple_parloop([inner], [buf_a])
  for tgt in (_metal_target(), _cuda_target()):
    assert any(v.construct == "nested_parloop" for v in check_target_hull(fn_nested, tgt))


def test_target_hull_atomic_and_metal_buffer_limits():
  """Verify atomic store rules (Metal vs CUDA) and Metal's 28-buffer hardware limit."""
  buf_f32 = ir.Var("a", BufType(Float32))
  buf_i64 = ir.Var("b", BufType(Int64))
  i = ir.Var("i", Int64)

  # Atomic add on float32: CUDA accepts, Metal rejects
  fn_atom_f32 = _make_simple_parloop([ir.Store(buf_f32, i, ir.Const(1.0, Float32), atomic="add")], [buf_f32])
  assert check_target_hull(fn_atom_f32, _cuda_target()) == []
  assert any(v.construct == "atomic:add" for v in check_target_hull(fn_atom_f32, _metal_target()))

  # CUDA supports 64-bit atomic addition. Metal rejects atomic stores here.
  fn_atom_i64 = _make_simple_parloop([ir.Store(buf_i64, i, ir.Const(1, Int64), atomic="add")], [buf_i64])
  assert not check_target_hull(fn_atom_i64, _cuda_target())
  assert any(v.construct == "atomic:add" for v in check_target_hull(fn_atom_i64, _metal_target()))

  # Metal > 28 buffer limit
  bufs = [ir.Var(f"b{k}", BufType(Float32)) for k in range(_METAL_MAX_BUFFERS + 2)]
  acc: ir.Expr = ir.Load(bufs[0], i)
  for b in bufs[1:-1]:
    acc = ir.Prim("add", (acc, ir.Load(b, i)), Float32)
  fn_many = _make_simple_parloop([ir.Store(bufs[-1], i, acc)], bufs)
  assert any(v.construct == "buffer_limit" for v in check_target_hull(fn_many, _metal_target()))
  assert check_target_hull(fn_many, _cuda_target()) == []


def test_cuda_warp_plan_checks_device_stages_instead_of_host_temporaries():
  tmp = ir.Var("tmp", BufType(Float32))
  fn = _make_simple_parloop([ir.Alloc(tmp, ir.Const(16, Int64))], [])
  loop = fn.body[0]
  n = fn.params[0]
  reduce = ir.IndexReduce((n,), (ir.Var("k", Int64),), [], [], loop.scope, fn.scope)
  stage = ir.WarpRowStage([], reduce, [])
  loop.warp_reduce = ir.WarpRowReducePlan((n,), (ir.Var("row", Int64),), n, [stage])
  assert check_target_hull(fn, _cuda_target()) == []
  assert [v.construct for v in check_target_hull(fn, _metal_target())] == ["device_alloc"]
  stage.after.append(ir.Assign(ir.Var("r", Int64), ir.RtCall("host_fn", (), Int64)))
  assert [v.construct for v in check_target_hull(fn, _cuda_target())] == ["rtcall:host_fn"]


@pytest.mark.parametrize("verify_ir", [True, False])
def test_pipeline_verify_target_hull_runs_before_backend_codegen(monkeypatch, verify_ir):
  backend = par.api.Backend("metal", parallel=True, threads=None, device_kind="metal")
  monkeypatch.setattr(par.api, "get_backend", lambda name=None: backend)
  monkeypatch.setattr(backend, "device", lambda: None)
  monkeypatch.setattr(backend, "build", lambda *args, **kwargs: pytest.fail("unexpected backend codegen"))

  @par.jit(backend="metal")
  def metal_f64(a):
    return np.sin(a) * 2.0

  x = np.linspace(0.0, 1.0, 1024, dtype=np.float64)
  with par.options(device_fallback="error", verify=verify_ir):
    with pytest.raises(BackendUnavailable, match="float64"):
      metal_f64.specialize(x)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_cuda_simulator_fail_fast_default_and_fallback_cache_isolation(tmp_path):
  """End-to-end CUDA simulator test: dynamic heap alloc inside parfor fails fast by default,
  falls back with warning under device_fallback='warn', and never poisons default 'error' cache."""
  code = """
import warnings
import numpy as np
import parakeet as par

@par.jit(backend="cuda")
def dyn_alloc_parfor(x):
  n = x.shape[0]
  out = np.empty(n, dtype=np.float32)

  def step(i):
    acc = np.float32(0.0)
    for k in range(1, 3):
      tmp = np.zeros(k, dtype=np.float32)
      tmp[0] = x[i] + np.float32(1.0)
      acc = tmp[0]
    out[i] = acc

  par.parfor(step, n)
  return out

x = np.arange(64, dtype=np.float32)

# 1. Default fail-fast raises BackendUnavailable BEFORE backend codegen
assert par.config.device_fallback == "error"
try:
  dyn_alloc_parfor(x)
except par.BackendUnavailable as e:
  assert "temporary arrays" in str(e)
else:
  raise SystemExit("expected BackendUnavailable by default")

# 2. Explicit device_fallback='warn' succeeds on CPU with FallbackWarning
with par.options(device_fallback="warn", device_threshold=1):
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    got = dyn_alloc_parfor(x)
  assert any(issubclass(w.category, par.FallbackWarning) for w in caught), caught
  np.testing.assert_allclose(got, x + 1.0)

# 3. Calling again under default device_fallback='error' must NOT reuse the cached fallback spec
try:
  dyn_alloc_parfor(x)
except par.BackendUnavailable:
  pass
else:
  raise SystemExit("cache leaked fallback specialization into device_fallback='error'")

# 4. Explicit device_fallback='silent' succeeds quietly
with par.options(device_fallback="silent", device_threshold=1):
  with warnings.catch_warnings():
    warnings.simplefilter("error", par.FallbackWarning)
    got2 = dyn_alloc_parfor(x)
  np.testing.assert_allclose(got2, x + 1.0)

print("cuda-hull-ok")
"""
  script = tmp_path / "cuda_hull.py"
  script.write_text(code)
  env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), *sys.path]), PARAKEET_CUDA_SIMULATE="1")
  env.pop("PARAKEET_DEVICE_FALLBACK", None)
  res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=300)
  assert res.returncode == 0 and "cuda-hull-ok" in res.stdout, res.stdout + res.stderr
