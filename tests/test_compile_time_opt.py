"""Unit tests for compile-time optimizations:
1. Precompiled header (.pch / .gch) caching, fallback, and clear_cache().
2. Giant CPU parakeet_entry optimization guard.
3. SSA dataclass __slots__ and fast-path IR / SSA expression & statement walkers.
4. O(N) SSA bufferize liveness and O(N) scoped visibility in verify() / verify_ssa().
5. Skipping redundant verify() calls on unchanged IR with zero false negatives.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet import ssa
from parakeet.backends import c as c_backend
from parakeet.backends import runtime_c, toolchain
from parakeet.errors import CCompilerError, InternalError
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import pipeline
from parakeet.transforms import verify as ir_verify


def _pw_kernel_a(x):
  return np.tanh(x * np.float32(1.5) + np.float32(0.25))


def _pw_kernel_b(x):
  return np.exp(-x * x * np.float32(0.5)) + np.float32(1.0)


def _pw_kernel_c(x):
  return np.sin(x * np.float32(2.0)) - np.float32(0.5)


def _pw_kernel_d(x):
  return np.cos(x * np.float32(3.0)) + np.float32(0.25)


# ---------------------------------------------------------------------------
# 1. PCH caching, fallback, clear_cache, and standalone failed_*.c
# ---------------------------------------------------------------------------


def test_pch_built_reused_and_cleared(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  x = np.linspace(-1.0, 1.0, 64, dtype=np.float32)

  ja = par.jit(_pw_kernel_a)
  ya = ja(x)
  np.testing.assert_allclose(ya, np.tanh(x * np.float32(1.5) + np.float32(0.25)), rtol=1e-5, atol=1e-6)

  tc = toolchain.get_toolchain()
  core_dir = tmp_path / "core"
  user_dir = tmp_path / "user"
  if tc.kind in ("clang", "gcc"):
    pch_ext = ".h.pch" if tc.kind == "clang" else ".h.gch"
    pch_files = list(core_dir.glob(f"parakeet_prelude_*{pch_ext}"))
    hdr_files = list(core_dir.glob("parakeet_prelude_*.h"))
    assert len(pch_files) == 1
    assert len(hdr_files) == 1
    mtime_before = pch_files[0].stat().st_mtime_ns

    # Second distinct kernel reuses the exact same PCH inode without rebuilding it
    jb = par.jit(_pw_kernel_b)
    yb = jb(x)
    np.testing.assert_allclose(yb, np.exp(-x * x * np.float32(0.5)) + np.float32(1.0), rtol=1e-5, atol=1e-6)
    assert pch_files[0].stat().st_mtime_ns == mtime_before

    # Standalone source in Specialization remains intact with full PRELUDE
    assert "parakeet_buf" in ja.specializations[0].source
    assert "parakeet_buf" in jb.specializations[0].source

    # Default clear_cache() clears user/ while preserving core/ PCH & support artifacts
    removed_user = par.clear_cache()
    if sys.platform != "win32":
      assert removed_user >= 2
      assert list(user_dir.glob("parakeet_*")) == []
    assert list(core_dir.glob(f"parakeet_prelude_*{pch_ext}")) == pch_files

    # clear_cache(include_core=True) must also delete core/parakeet_prelude_* files
    removed_all = par.clear_cache(include_core=True)
    assert removed_all >= 2
    assert list(core_dir.glob("parakeet_prelude_*")) == []
    if sys.platform != "win32":
      assert list(core_dir.glob("parakeet_*")) == []


@pytest.mark.skipif(sys.platform == "win32", reason="requires hidden ELF or Mach-O symbols")
def test_cached_gemm_support_is_private_and_reused(tmp_path, monkeypatch):
  import ctypes

  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  tc = toolchain.get_toolchain()
  if tc.kind not in ("gcc", "clang"):
    pytest.skip("needs a toolchain with hidden symbol support")
  mtime = None
  # Link a call with an empty contraction, exercising the zero-fill path
  # without requiring a particular BLAS library on the test machine.
  for name in ("first", "second"):
    source = (
      runtime_c.PRELUDE
      + """
PARAKEET_EXPORT int32_t NAME(void) {
  parakeet_call rt = {0};
  parakeet_buf buf = {0};
  float output = 1;
  buf.data = &output;
  parakeet_gemm(&rt, 0, &buf, 0, &buf, 0, 1, 0, &buf, 0, 1, 0, 1, 1, 0);
  return output == 0;
}
""".replace("NAME", name)
    )
    path = toolchain.compile_shared(source, prelude=runtime_c.PRELUDE, uses_gemm=True)
    lib = ctypes.CDLL(str(path))
    assert getattr(lib, name)() == 1
    assert not hasattr(lib, "parakeet_gemm")
    [obj] = (tmp_path / "core").glob("parakeet_gemm_*.o")
    if mtime is None:
      mtime = obj.stat().st_mtime_ns
    assert obj.stat().st_mtime_ns == mtime
  par.clear_cache()
  assert obj.exists()
  par.clear_cache(include_core=True)
  assert not obj.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="requires hidden ELF or Mach-O symbols")
def test_failed_dense_support_build_uses_standalone_fallback(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  if toolchain.get_toolchain().kind not in ("gcc", "clang"):
    pytest.skip("needs a toolchain with hidden symbol support")
  run = toolchain._run
  attempted = []

  def fail_support(cmd, timeout):
    if "-c" in cmd and any(str(arg).endswith(("/pool.c", "/workers.c")) for arg in cmd):
      attempted.append(True)
      raise OSError("support object unavailable")
    return run(cmd, timeout)

  monkeypatch.setattr(toolchain, "_run", fail_support)
  source = runtime_c.PRELUDE + "\nPARAKEET_EXPORT int answer(void) { return 42; }"
  path = toolchain.compile_shared(source, prelude=runtime_c.PRELUDE, uses_gemm=True)
  assert attempted and toolchain.load(path).answer() == 42
  assert not list((tmp_path / "core").glob("parakeet_gemm_*.o"))


@pytest.mark.skipif(sys.platform == "win32", reason="hidden pool symbols require ELF or Mach-O")
def test_pool_object_reused_but_allocator_state_is_module_local(tmp_path, monkeypatch):
  import ctypes

  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  monkeypatch.setenv("PARAKEET_CPU_POOL_MB", "2")
  if toolchain.get_toolchain().kind not in ("gcc", "clang"):
    pytest.skip("needs a toolchain with hidden symbol support")

  def build(name):
    code = (
      runtime_c.PRELUDE
      + f"""
PARAKEET_EXPORT void {name}(void) {{
  void* p = parakeet_cpu_pool_alloc(PARAKEET_PAGE, 65536);
  if (p) parakeet_cpu_pool_free(p, 65536);
}}
"""
    )
    return toolchain.load(toolchain.compile_shared(code, prelude=runtime_c.PRELUDE))

  def count(lib):
    stats = (ctypes.c_int64 * 3)()
    lib.parakeet_cpu_pool_stats(stats)
    return stats[0]

  a = build("allocate_a")
  (obj,) = (tmp_path / "core").glob("parakeet_pool_*.o")
  original = obj.stat().st_mtime_ns
  b = build("allocate_b")
  assert obj.stat().st_mtime_ns == original
  a.allocate_a()
  assert (count(a), count(b)) == (1, 0)
  b.allocate_b()
  a.parakeet_cpu_pool_clear()
  assert (count(a), count(b)) == (0, 1)
  par.clear_cache()
  assert obj.exists()
  par.clear_cache(include_core=True)
  assert not obj.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="hidden pool symbols require ELF or Mach-O")
def test_pool_object_failure_retries_standalone_source(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  run = toolchain._run

  def fail_pool(cmd, timeout):
    if "-c" in cmd and any(str(arg).endswith("/pool.c") for arg in cmd):
      raise OSError("object build failed")
    return run(cmd, timeout)

  monkeypatch.setattr(toolchain, "_run", fail_pool)
  src = runtime_c.PRELUDE + "\nPARAKEET_EXPORT int answer(void) { return 42; }"
  mod = toolchain.load(toolchain.compile_shared(src, prelude=runtime_c.PRELUDE))
  assert mod.answer() == 42
  assert mod.parakeet_cpu_pool_clear
  assert not list((tmp_path / "core").glob("parakeet_pool_*.o"))


def test_pch_returns_none_on_msvc():
  fake_msvc = toolchain.Toolchain(cc=("cl.exe",), kind="msvc", version="MSVC 19", flags=("/O2",))
  assert toolchain._get_prelude_pch(fake_msvc, runtime_c.PRELUDE) is None


def test_pch_fallback_on_pch_build_failure(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  orig_run = toolchain._run

  def fail_pch_only(cmd, timeout=120.0):
    if "-x" in cmd and "c-header" in cmd:
      raise OSError("simulated PCH build failure")
    return orig_run(cmd, timeout)

  monkeypatch.setattr(toolchain, "_run", fail_pch_only)
  x = np.ones(32, dtype=np.float32)
  j = par.jit(_pw_kernel_a)
  y = j(x)
  np.testing.assert_allclose(y, np.tanh(x * np.float32(1.5) + np.float32(0.25)), rtol=1e-5, atol=1e-6)
  assert list((tmp_path / "core").glob("parakeet_prelude_*.pch")) == []


def test_pch_fallback_on_compile_failure_keeps_standalone_failed_source(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  bad_src = f"/* bad module */\n{runtime_c.PRELUDE}\nint broken(void) {{ this_is_not_valid_c; }}\n"
  with pytest.raises(CCompilerError) as excinfo:
    toolchain.compile_shared(bad_src, prelude=runtime_c.PRELUDE)
  failed_files = list((tmp_path / "user").glob("failed_*.c"))
  assert len(failed_files) == 1
  kept_text = failed_files[0].read_text()
  # failed_<digest>.c must remain 100% standalone (with PRELUDE intact)
  assert "parakeet_buf" in kept_text
  assert "this_is_not_valid_c" in kept_text
  assert excinfo.value.source_path == str(failed_files[0])


# ---------------------------------------------------------------------------
# 2. Giant CPU parakeet_entry optimization guard
# ---------------------------------------------------------------------------


def test_nested_integer_bounds_print_each_operand_once():
  x = ir.Var("length", Int64)
  expr = x
  for i in range(12):
    expr = (ops.imin if i % 2 else ops.imax)(expr, ops.const(i + 1))
  fn = ir.Function("bounds", [x], [], [expr], ir.Scope("function"))
  source = c_backend.HostEmitter(fn).expr(expr)
  assert source.count(x.name) == 1
  assert source.count("parakeet_min_int64(") == 6
  assert source.count("parakeet_max_int64(") == 6


def test_giant_cpu_entry_guard_wraps_only_entry():
  fn_scope = ir.Scope("function")
  n = ir.Var("n", Int64)
  out_buf = ir.Var("out", BufType(Float32))
  body: list[ir.Stmt] = []
  # Emit >500 straight-line statements with zero direct CPU loops inside parakeet_entry
  prev: ir.Expr = n
  for i in range(520):
    v = ir.Var(f"t{i}", Int64)
    body.append(ir.Assign(v, ops.iadd(prev, ops.ONE)))
    prev = v
  body.append(ir.Alloc(out_buf, ops.ONE))
  fn_scope.owned.append(out_buf)
  body.append(ir.Store(out_buf, ops.ZERO, ir.Cast(prev, Float32)))
  body.append(ir.Incref(out_buf))
  fn = ir.Function(
    name="giant_entry_test",
    params=[n],
    body=body,
    results=[ir.ArrayResult(out_buf, ops.ZERO, (ops.ONE,), (ops.ONE,), Float32)],
    scope=fn_scope,
  )
  src = c_backend.HostEmitter(fn, device=None).module()
  assert "#pragma clang optimize off" in src
  assert "#pragma clang optimize on" in src
  off_pos = src.index("#pragma clang optimize off")
  entry_pos = src.index("parakeet_entry(")
  on_pos = src.index("#pragma clang optimize on")
  assert off_pos < entry_pos < on_pos


# ---------------------------------------------------------------------------
# 3. SSA dataclass __slots__ and fast-path walkers
# ---------------------------------------------------------------------------


def test_ssa_stmt_dataclasses_have_slots():
  slotted_classes = (
    ssa.TensorType,
    ssa.IndexTileHint,
    ssa.Map,
    ssa.Reduce,
    ssa.RecurInitRegion,
    ssa.Recur,
    ssa.Expand,
    ssa.ScatterUpdate,
    ssa.Scatter,
    ssa.SliceView,
    ssa.SetItem,
    ssa.SetSlice,
    ssa.LiteralTensor,
    ssa.Const,
    ssa.BridgeFromBuf,
    ssa.BridgeToBuf,
    ssa.Phi,
    ssa.If,
    ssa.ForRange,
    ssa.While,
    ssa.Check,
    ssa.CallSub,
    ssa.LegacyStmt,
  )
  for cls in slotted_classes:
    assert "__slots__" in cls.__dict__, f"{cls.__name__} missing __slots__"
  # ssa.Function remains flexible for metadata (_ssa_lift_stats, _ssa_ad_meta)
  v = ssa.Val("x", Int64)
  s_const = ssa.Const(v, ir.Const(1, Int64))
  assert not hasattr(s_const, "__dict__")
  fn = ssa.Function("f", [v], [s_const], [v])
  fn._ssa_lift_stats = {"ok": True}
  assert fn._ssa_lift_stats["ok"] is True


def test_fast_path_ir_and_ssa_walkers():
  buf = ir.Var("b", BufType(Float32))
  idx = ir.Var("i", Int64)
  expr = ir.Prim("add", (ir.Load(buf, idx), ir.Cast(ir.Const(2, Int64), Float32)), Float32)
  visited = list(ir.walk_expr(expr))
  assert visited[0] is expr
  assert buf in visited and idx in visited
  assert len(visited) == 6
  assert list(ir.walk_expr(idx)) == [idx]
  assert ir.children(idx) == ()
  assert ir.children(expr) == expr.args

  # SSA Val and TensorGet subclass ir.Expr: walk_ssa_expr visits tensor + coords, ir.walk_expr handles safely
  tval = ssa.Val("t", ssa.TensorType(Float32, (ir.Const(4, Int64),)))
  tg = ssa.TensorGet(tval, (idx,))
  ssa_expr = ir.Prim("mul", (tg, ir.Const(3.0, Float32)), Float32)
  ssa_visited = list(ssa.walk_ssa_expr(ssa_expr))
  assert tg in ssa_visited and tval in ssa_visited and idx in ssa_visited
  assert ir.children(tg) == ()
  assert ssa.ssa_expr_children(tg) == (tval, idx)


# ---------------------------------------------------------------------------
# 4. Scoped visibility isolation in verify() and verify_ssa()
# ---------------------------------------------------------------------------


def test_verify_scoped_isolation_rejects_leaked_map_local():
  fn_scope = ir.Scope("function")
  m_scope = ir.Scope("map", parent=fn_scope)
  n = ir.Var("n", Int64)
  i = ir.Var("i", Int64)
  local_v = ir.Var("local_v", Int64)
  out_v = ir.Var("out_v", Int64)
  fn = ir.Function(
    name="leak_test",
    params=[n],
    body=[
      ir.IndexMap((n,), (i,), [ir.Assign(local_v, ops.iadd(i, ops.ONE))], m_scope),
      ir.Assign(out_v, local_v),  # illegal leak of map body local!
    ],
    results=[out_v],
    scope=fn_scope,
  )
  with pytest.raises(InternalError, match="not in scope"):
    ir_verify.verify(fn, "leak check")


def test_verify_ssa_scoped_isolation_rejects_leaked_if_branch_ssa():
  cond = ir.Var("c", par.ndtypes.Bool)
  v_then = ssa.Val("vt", Int64)
  v_else = ssa.Val("ve", Int64)
  v_out = ssa.Val("vo", Int64)
  fn = ssa.Function(
    name="ssa_leak",
    params=[cond],
    body=[
      ssa.If(
        cond=cond,
        then=[ssa.Const(v_then, ir.Const(1, Int64))],
        orelse=[ssa.Const(v_else, v_then)],  # illegal cross-branch use!
        phis=(),
      ),
      ssa.Const(v_out, ir.Const(0, Int64)),
    ],
    results=[v_out],
  )
  with pytest.raises(InternalError, match="used before definition"):
    ssa.verify_ssa(fn, "branch leak")


# ---------------------------------------------------------------------------
# 5. Pipeline skips redundant verify() on unchanged IR with zero false negatives
# ---------------------------------------------------------------------------


def test_pipeline_skips_redundant_verify_and_catches_unnotified_mutation(monkeypatch):
  # Part A: verify() is called fewer times than total passes on simple pointwise IR
  verify_phases: list[str] = []
  orig_verify = pipeline.verify

  def spy_verify(fn, phase="", **kw):
    verify_phases.append(phase)
    return orig_verify(fn, phase, **kw)

  monkeypatch.setattr(pipeline, "verify", spy_verify)
  x = np.ones(16, dtype=np.float32)
  par.jit(_pw_kernel_c)(x)
  # Simple pointwise kernel has ~20 passes in PASSES; skipping unchanged passes keeps verify calls small
  assert len(verify_phases) <= 8

  # Part B: a custom/monkeypatched pass that accepts ctx and mutates IR WITHOUT calling
  # ctx.notify_* MUST still be verified and raise InternalError immediately!
  def broken_pass_no_notify(fn, options, ctx=None):
    # Inject a reference to an undefined variable without notifying ctx
    undef = ir.Var("undefined_ghost", Int64)
    fn.body.append(ir.Assign(ir.Var("bad", Int64), undef))

  monkeypatch.setattr(pipeline, "PASSES", [("broken pass", broken_pass_no_notify)])
  with pytest.raises(InternalError, match="undefined_ghost"):
    par.jit(_pw_kernel_d)(x)


def test_source_lookup_indexes_each_module_once(monkeypatch):
  import ast
  from parakeet.frontend import source

  def identity(fn):
    return fn

  @identity
  def decorated(x):
    return x + 1

  def another(x):
    return x - 1

  monkeypatch.setattr(source, "_module_cache", {})
  monkeypatch.setattr(source, "_source_cache", {})
  walk = ast.walk
  visits = []

  def track_walk(tree):
    if isinstance(tree, ast.Module):
      visits.append(tree)
    return walk(tree)

  monkeypatch.setattr(ast, "walk", track_walk)
  for fn in (decorated, another):
    node = source.get_source(fn).node
    assert node.name == fn.__name__
    assert node.lineno == fn.__code__.co_firstlineno + (fn is decorated)
  assert len(visits) == 1


@pytest.mark.skipif(sys.platform == "win32", reason="split CPU builds use hidden ELF or Mach-O symbols")
def test_parallel_cpu_build_reuses_pool_and_cached_library(tmp_path, monkeypatch):
  import ctypes

  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  monkeypatch.setenv("PARAKEET_CPU_POOL_MB", "2")
  scope = ir.Scope("function")
  buf = ir.Var("out", BufType(Int64))
  scope.owned.append(buf)
  body = [ir.Alloc(buf, ops.ONE)]
  for i in range(16):
    inner = ir.Scope("loop", parent=scope)
    scratch = ir.Var("scratch", BufType(Int64))
    inner.owned.append(scratch)
    work = [
      ir.Alloc(scratch, ops.const(8192)),
      ir.Store(scratch, ops.ZERO, ops.const(i)),
      ir.Store(buf, ops.ZERO, ir.Load(scratch, ops.ZERO)),
      ir.Release(scratch),
    ]
    chunk, start, stop = (ir.Var(name, Int64) for name in ("chunk", "start", "stop"))
    body.append(ir.ParLoop(ops.ONE, ops.ONE, chunk, start, stop, work, inner))
  fn = ir.Function("workers", [], body, [ir.Load(buf, ops.ZERO)], scope)
  builds = []
  compile_split = toolchain._compile_split_workers

  def track(*args, **kwargs):
    builds.append(compile_split(*args, **kwargs))
    return builds[-1]

  monkeypatch.setattr(toolchain, "_compile_split_workers", track)
  with par.options(num_threads=2, opt_level=3):
    mod = c_backend.CModule(fn)
    assert c_backend.CModule(fn).path == mod.path
    assert builds == [True]
    assert "static void parakeet_body_0" in mod.source
    assert not hasattr(mod.lib, "parakeet_body_0")
    ia = (ctypes.c_int64 * runtime_c.HEADER_SLOTS)()
    out = (ctypes.c_int64 * 1)()
    err = (ctypes.c_int64 * 5)()
    assert mod.entry(ia, None, out, None, err) == 0
    assert out[0] == 15
    stats = (ctypes.c_int64 * 3)()
    mod.lib.parakeet_cpu_pool_stats(stats)
    assert tuple(stats) == (1, 65536, 15)
    with par.options(num_threads=1):
      single = c_backend.CModule(fn)
      assert single.path != mod.path
      assert single.entry(ia, None, out, None, err) == 0
      assert out[0] == 15
      assert builds == [True]


@pytest.mark.skipif(sys.platform == "win32", reason="split CPU builds use hidden ELF or Mach-O symbols")
def test_parallel_cpu_build_falls_back_to_standalone_source(tmp_path, monkeypatch):
  monkeypatch.setattr(par.config, "cache_dir", str(tmp_path))
  source = "int answer(void) { return 42; }"
  path = toolchain.compile_shared(source, units=(source, "#error split compilation unavailable"))
  assert toolchain.load(path).answer() == 42
  assert not list((tmp_path / "user").glob("parakeet_build_*"))


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64])
def test_native_integer_bounds_keep_operand_type(dtype):
  @par.jit
  def bounds(x, y):
    return np.minimum(x, y), np.maximum(x, y)

  limits = np.iinfo(dtype)
  x = np.array([limits.min, 1, limits.max, limits.min, limits.max], dtype=dtype)
  y = x[::-1].copy()
  with par.options(backend="c", verify=True):
    for out, expected in zip(bounds(x, y), bounds.fn(x, y), strict=True):
      assert out.dtype == dtype
      np.testing.assert_array_equal(out, expected)
