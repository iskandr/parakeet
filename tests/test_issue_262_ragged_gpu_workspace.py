"""Tests for Issue #262: runtime IndexReduce(max) pre-pass for GPU per-lane workspace hoisting."""

import sys

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import BufType
from parakeet.syntax import ir, ops
from parakeet.transforms.analysis import BufferInfo
from parakeet.transforms.private_storage import lift_private_storage
from parakeet.transforms.verify import verify


@par.jit
def _two_ragged_allocs(a, b):
  """Two hoisted lane-private allocations with different lane-varying counts and dtypes."""

  def row(i):
    ra = a[i]
    rb = b[i]
    na = len(ra)
    nb = len(rb)
    tmp_i = np.zeros(na + 1, dtype=np.int64)
    tmp_f = np.zeros(nb + 2, dtype=np.float32)
    for j in range(na):
      tmp_i[j + 1] = tmp_i[j] + np.int64(ra[j])
    for j in range(nb):
      tmp_f[j + 1] = tmp_f[j] + np.float32(rb[j])
    return np.float64(tmp_i[na]) + np.float64(tmp_f[nb])

  return par.imap(row, len(a))


@par.jit
def _unclamped_lengths_alloc(lengths, values):
  """Per-lane allocation sized directly by an unclamped array load ``lengths[i]``."""

  def row(i):
    n = lengths[i]
    buf = np.zeros(n, dtype=np.int64)
    for j in range(n):
      buf[j] = values[j] + j
    acc = np.int64(0)
    for j in range(n):
      acc += buf[j]
    return acc

  return par.imap(row, len(lengths))


@par.jit
def _signed_diff_alloc(hi, lo):
  """Per-lane allocation count derived from a signed subtraction that can be <= 0."""

  def row(i):
    diff = hi[i] - lo[i]
    if diff <= 0:
      return np.int64(0)
    buf = np.zeros(diff, dtype=np.int64)
    for j in range(diff):
      buf[j] = j + 1
    total = np.int64(0)
    for j in range(diff):
      total += buf[j]
    return total

  return par.imap(row, len(hi))


@par.jit
def _wrapping_mul_alloc(lengths):
  """Per-lane allocation count ``2 * lengths[i]`` in wrapping int64 arithmetic."""

  def row(i):
    n = np.int64(2) * lengths[i]
    buf = np.zeros(n, dtype=np.int64)
    buf[0] = n
    buf[n - 1] = n
    return buf[0] + buf[n - 1]

  return par.imap(row, len(lengths))


def _check_ir_and_codegen():
  from copy import deepcopy

  from benchmarks.bio_inputs import edit_rows, gotoh_rows, paired_sequences
  from parakeet.backends.cuda import CudaDevice, CudaPlanner
  from parakeet.backends.metal import MetalPlanner
  from parakeet.backends.ptx import emit_ptx_kernel

  def capture_post_workspace(fn, args):
    captured = {}

    def trace(stage, f):
      if stage == "private workspace tiling":
        captured["fn"] = deepcopy(f)

    with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
      lowered = fn.trace_passes(*args, _trace=trace)
    return captured["fn"], lowered

  # 1. Ragged edit_rows (list[str] and RaggedArray): must emit 1 IndexReduce(max) pre-pass,
  #    NOT static len(values) bound. The two identical n_words allocs share 1 fold while
  #    256 * n_words is reduced directly (never factored across max without overflow proof).
  a_str = ["ACGT" * 64] * 10
  b_str = ["ACGTA" * 51 + "C"] * 10
  a_rag = par.RaggedArray.from_sequences([np.frombuffer(s.encode("ascii"), np.uint8) for s in a_str])
  b_rag = par.RaggedArray.from_sequences([np.frombuffer(s.encode("ascii"), np.uint8) for s in b_str])

  for args in ((a_str, b_str), (a_rag, b_rag)):
    ws_fn, lowered = capture_post_workspace(edit_rows, args)
    reduces = [s for s in ws_fn.body if isinstance(s, ir.IndexReduce)]
    assert len(reduces) == 1, f"expected 1 pre-pass IndexReduce, got {len(reduces)}"
    pre = reduces[0]
    assert pre.parallel is True
    assert len(pre.folds) == 2
    assert all(f.op == "max" and isinstance(f.init, ir.Const) and f.init.value == 0 for f in pre.folds)

    # workspace_tile must depend on the runtime pre-pass results, NOT on a_0_n0 (len(values)).
    values_len_uid = ws_fn.params[0].shape[0].uid
    tile_assigns = [s for s in ws_fn.body if isinstance(s, ir.Assign) and s.var.name.startswith("workspace_tile")]
    assert len(tile_assigns) == 1
    # Check that workspace_stride / workspace_tile do NOT reference len(values) directly.
    post_pre = ws_fn.body[ws_fn.body.index(pre) + 1 :]
    for_idx = next(i for i, s in enumerate(post_pre) if isinstance(s, ir.ForRange))
    sizing_stmts = post_pre[:for_idx]
    sizing_vars = {
      x.uid for s in sizing_stmts for e in ir.stmt_exprs(s) for x in ir.walk_expr(e) if isinstance(x, ir.Var)
    }
    assert all(f.result.uid in sizing_vars for f in pre.folds)
    assert values_len_uid not in sizing_vars

    # CUDA and Metal planners must cleanly accept both the pre-pass and tiled ParLoops.
    dev = CudaDevice.get()
    cplanner, mplanner = CudaPlanner(dev), MetalPlanner(dev)
    parloops = [s for s in ir.walk_stmts(lowered.body) if isinstance(s, ir.ParLoop)]
    assert len(parloops) == 2
    for lp in parloops:
      free = cplanner.free_vars(lp)
      cplan = cplanner.generate(lp, free)
      mplan = mplanner.generate(lp, free)
      assert cplan.source and mplan.source

  # 2. Ragged gotoh_rows: all 6 allocations deduplicated into 1 IndexReduce(max) fold.
  ws_gotoh, _ = capture_post_workspace(gotoh_rows, (a_str, b_str))
  gotoh_reds = [s for s in ws_gotoh.body if isinstance(s, ir.IndexReduce)]
  assert len(gotoh_reds) == 1
  assert len(gotoh_reds[0].folds) == 1
  assert gotoh_reds[0].folds[0].op == "max"

  # 3. Prepacked 2D edit_rows: exact uniform size -> NO IndexReduce pre-pass emitted.
  a2d, b2d = paired_sequences(10, 256, 0.1, 7)
  ws_2d, _ = capture_post_workspace(edit_rows, (a2d, b2d))
  assert not any(isinstance(s, ir.IndexReduce) for s in ws_2d.body)

  # 4. Multiple distinct lane-varying allocations in one map -> 1 IndexReduce with 2 folds.
  ws_multi, lowered_multi = capture_post_workspace(_two_ragged_allocs, (a_rag, b_rag))
  multi_reds = [s for s in ws_multi.body if isinstance(s, ir.IndexReduce)]
  assert len(multi_reds) == 1
  assert len(multi_reds[0].folds) == 2
  assert all(f.op == "max" and isinstance(f.init, ir.Const) and f.init.value == 0 for f in multi_reds[0].folds)
  assert any(isinstance(s, ir.ParLoop) for s in ir.walk_stmts(lowered_multi.body))

  # 5. Unclamped lengths kernel: CUDA, Metal, and PTX codegen handle runtime-sized workspace cleanly.
  lens = np.array([3, 1, 5, 0, 2], dtype=np.int64)
  vals = np.arange(10, dtype=np.int64)
  ws_unclamped, lowered_unclamped = capture_post_workspace(_unclamped_lengths_alloc, (lens, vals))
  assert len([s for s in ws_unclamped.body if isinstance(s, ir.IndexReduce)]) == 1
  dev = CudaDevice.get()
  cplanner, mplanner = CudaPlanner(dev), MetalPlanner(dev)
  parloops = [s for s in ir.walk_stmts(lowered_unclamped.body) if isinstance(s, ir.ParLoop)]
  assert len(parloops) == 2
  for idx, lp in enumerate(parloops):
    free = cplanner.free_vars(lp)
    plan = cplanner.generate(lp, free)
    mplan = mplanner.generate(lp, free)
    assert plan.source and mplan.source
    ptx = emit_ptx_kernel(plan, f"k_{idx}")
    if lp.kind == "map":
      assert ptx is not None and ".entry" in ptx


def _check_cuda_runtime_and_tiling():
  from benchmarks.bio_inputs import edit_rows, gotoh_rows, paired_sequences
  from parakeet.backends.cuda import CudaDevice

  def assert_parity(fn, args, *, check_launches=False):
    ref_c = fn(*args, _backend="c")
    ref_mc = fn(*args, _backend="multicore")
    np.testing.assert_allclose(ref_mc, ref_c, rtol=1e-6, atol=1e-6)
    with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
      dev = CudaDevice.get()
      before = dev.launches
      got = fn(*args)
      launches = dev.launches - before
    np.testing.assert_allclose(got, ref_c, rtol=1e-6, atol=1e-6)
    if check_launches:
      assert launches > 0
    return launches

  # 1. Core issue #262 regression: 1,000 x 256 ragged edit_distance!
  #    Static len(values) = 256,000 used to produce workspace_tile = 1 (1,000 launches).
  #    With IndexReduce(max), max_len = 256 -> workspace_tile = 508 -> only 3 launches
  #    (1 pre-pass + 2 tiles), matching prepacked (2 tiles)!
  a_arr, b_arr = paired_sequences(1000, 256, 0.1, 262)
  a_str = [bytes(r).decode("ascii") for r in a_arr]
  b_str = [bytes(r).decode("ascii") for r in b_arr]
  a_rag = par.RaggedArray.from_sequences(list(a_arr))
  b_rag = par.RaggedArray.from_sequences(list(b_arr))

  launches_2d = assert_parity(edit_rows, (a_arr, b_arr), check_launches=True)
  launches_str = assert_parity(edit_rows, (a_str, b_str), check_launches=True)
  launches_rag = assert_parity(edit_rows, (a_rag, b_rag), check_launches=True)
  # Prepacked 1000x256 takes 2 tile launches (508 + 492); ragged takes 1 pre-pass + 2 tiles = 3.
  assert launches_2d <= 4, f"expected few prepacked launches, got {launches_2d}"
  assert launches_str == launches_2d + 1, f"expected ragged launches ({launches_str}) == prepacked ({launches_2d}) + 1"
  assert launches_rag == launches_2d + 1, (
    f"expected RaggedArray launches ({launches_rag}) == prepacked ({launches_2d}) + 1"
  )

  # 2. Uniform ragged lengths (32 x 64)
  u_a, u_b = paired_sequences(32, 64, 0.15, 11)
  assert_parity(
    edit_rows, ([bytes(r).decode("ascii") for r in u_a], [bytes(r).decode("ascii") for r in u_b]), check_launches=True
  )

  # 3. Highly skewed ragged lengths: one long row + many short rows (at start, middle, end)
  rng = np.random.default_rng(2620)
  alph = np.array(list("ACGT"))

  def rand_str(n):
    return "".join(alph[rng.integers(0, 4, n)])

  for pos in (0, 25, 49):
    sk_a = [rand_str(int(rng.integers(4, 13))) for _ in range(50)]
    sk_b = [rand_str(int(rng.integers(4, 13))) for _ in range(50)]
    sk_a[pos] = rand_str(300)
    sk_b[pos] = rand_str(280)
    assert_parity(edit_rows, (sk_a, sk_b), check_launches=True)

  # All short rows (500 rows of length 4 -> concatenated len(values) = 2000, max row = 4)
  short_a = [rand_str(4) for _ in range(500)]
  short_b = [rand_str(4) for _ in range(500)]
  launches_short = assert_parity(edit_rows, (short_a, short_b), check_launches=True)
  assert launches_short <= 3

  # Long a[i] paired with empty b[i] == "" (branch skips alloc -> contributes 0 to max)
  guarded_a = [rand_str(400), rand_str(8), rand_str(12), rand_str(500)]
  guarded_b = ["", rand_str(8), rand_str(10), ""]
  assert_parity(edit_rows, (guarded_a, guarded_b), check_launches=True)

  # 4. Empty rows: mixed empty/non-empty and all-empty (max_count == 0)
  assert_parity(edit_rows, (["", "ACGT", "AAA", ""], ["A", "", "AGT", ""]), check_launches=True)
  assert_parity(edit_rows, (["", "", "", ""], ["", "", "", ""]), check_launches=True)

  # 5. Empty batch (N == 0): empty RaggedArray
  empty_rag = par.RaggedArray(np.empty(0, dtype=np.uint8), np.array([0], dtype=np.int64))
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    res_empty_rag = edit_rows(empty_rag, empty_rag)
  assert res_empty_rag.shape == (0,)
  np.testing.assert_array_equal(res_empty_rag, edit_rows(empty_rag, empty_rag, _backend="c"))

  # 6. Single row (N == 1)
  assert_parity(edit_rows, (["ACGTACGTACGT"], ["ACGTTCGATCGT"]), check_launches=True)

  # 7. Multiple hoisted allocations with different lane-varying sizes and element types
  rag_a = par.RaggedArray.from_sequences([np.arange(k, dtype=np.int32) for k in (0, 5, 1, 40, 3, 0, 12)])
  rag_b = par.RaggedArray.from_sequences([np.arange(k, dtype=np.int32) for k in (7, 0, 25, 2, 0, 15, 4)])
  assert_parity(_two_ragged_allocs, (rag_a, rag_b), check_launches=True)
  empty_i32_rag = par.RaggedArray(np.empty(0, dtype=np.int32), np.array([0], dtype=np.int64))
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    assert _two_ragged_allocs(empty_i32_rag, empty_i32_rag).shape == (0,)

  # 8. Unclamped lane-varying lengths and negative signed subtraction clamped to >= 0
  lens = np.array([0, 3, 15, 0, 7, 1, 20], dtype=np.int64)
  vals = np.arange(32, dtype=np.int64)
  assert_parity(_unclamped_lengths_alloc, (lens, vals), check_launches=True)
  assert_parity(_unclamped_lengths_alloc, (np.zeros(5, dtype=np.int64), vals), check_launches=True)
  assert_parity(_unclamped_lengths_alloc, (np.empty(0, dtype=np.int64), vals))

  hi = np.array([5, 2, 10, 0, -3, 7], dtype=np.int64)
  lo = np.array([2, 8, 10, 4, -1, 1], dtype=np.int64)
  assert_parity(_signed_diff_alloc, (hi, lo), check_launches=True)
  assert_parity(
    _signed_diff_alloc, (np.array([1, 2], dtype=np.int64), np.array([5, 6], dtype=np.int64)), check_launches=True
  )

  # 9. Ragged gotoh_rows parity (uniform, skewed, empty row, empty batch)
  assert_parity(gotoh_rows, (["ACGT", "TTTTTT", "", "A"], ["AGGT", "TT", "AC", ""]), check_launches=True)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    assert gotoh_rows(empty_rag, empty_rag).shape == (0,)

  # 10. Wrapping int64 multiply in alloc count: 2 * [-2**63 + 1, -2**63 + 2] == [2, 4]
  wrap_lens = np.array([-(1 << 63) + 1, -(1 << 63) + 2], dtype=np.int64)
  assert_parity(_wrapping_mul_alloc, (wrap_lens,), check_launches=True)

  # 11. Error checks in the pre-pass preserve exact Python exceptions (no OOB GPU read)
  with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=True):
    with pytest.raises(IndexError):
      edit_rows(["AC", "GT", "AA"], ["AC"])
    bad_rag = par.RaggedArray(np.array([65, 67], dtype=np.uint8), np.array([0, 2, 1], dtype=np.int64))
    good_rag = par.RaggedArray(np.array([65, 67], dtype=np.uint8), np.array([0, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="non-decreasing"):
      edit_rows(bad_rag, good_rag)


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_issue_262_ir_and_codegen_cuda_sim(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_issue_262_ragged_gpu_workspace import _check_ir_and_codegen\n_check_ir_and_codegen()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="CUDA simulator requires a POSIX C++ toolchain")
def test_issue_262_ragged_gpu_workspace_cuda_sim(tmp_path):
  from tests.test_backends import run_script

  proc = run_script(
    tmp_path,
    "from tests.test_issue_262_ragged_gpu_workspace import _check_cuda_runtime_and_tiling\n_check_cuda_runtime_and_tiling()",
    PARAKEET_CUDA_SIMULATE="1",
  )
  assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Pure-IR soundness and safe-fallback unit tests for lift_private_storage
# ---------------------------------------------------------------------------


def _make_fn_with_map(params, body_stmts, n_expr, idx_var, map_scope, out_buf):
  fn_scope = ir.Scope("function")
  fn_scope.owned.append(out_buf)
  map_scope.parent = fn_scope
  m = ir.IndexMap((n_expr,), (idx_var,), body_stmts, map_scope, parallel=True)
  fn = ir.Function(
    name="test_fn",
    params=params,
    body=[ir.Alloc(out_buf, n_expr), m],
    results=[ir.ArrayResult(out_buf, ops.ZERO, (n_expr,), (ops.ONE,), ops.I)],
    scope=fn_scope,
  )
  return fn, m


def test_impure_count_falls_back_safely():
  n = ir.Var("n", ops.I)
  out_buf = ir.Var("out", BufType(ops.I))
  i = ir.Var("i", ops.I)
  tmp = ir.Var("tmp", BufType(ops.I))
  raw = ir.Var("raw", ops.I)
  clamped = ir.Var("clamped", ops.I)

  # 1. Bounded impure RtCall: must fall back to static bound (64), NEVER emit IndexReduce or duplicate RtCall.
  m_scope = ir.Scope("map")
  m_scope.owned.append(tmp)
  body = [
    ir.Assign(raw, ir.RtCall("impure_count", (i,), ops.I, pure=False)),
    ir.Assign(clamped, ops.imin(raw, ir.Const(64, ops.I))),
    ir.Alloc(tmp, clamped),
    ir.Store(tmp, ops.ZERO, ops.ONE),
    ir.Store(out_buf, i, ir.Load(tmp, ops.ZERO)),
    ir.ReleaseScope(m_scope),
  ]
  fn, m = _make_fn_with_map([n], body, n, i, m_scope, out_buf)
  info = BufferInfo.analyze(fn)
  lifted = lift_private_storage(m, fn.scope, 4096, {out_buf.uid, n.uid}, {n.uid}, info=info)
  assert lifted is not None
  assert not any(isinstance(s, ir.IndexReduce) for s in lifted)
  # Impure call appears only once (inside the tiled map body, not duplicated).
  impure_calls = [
    x
    for s in ir.walk_stmts(lifted)
    for e in ir.stmt_exprs(s)
    for x in ir.walk_expr(e)
    if isinstance(x, ir.RtCall) and x.name == "impure_count"
  ]
  assert len(impure_calls) == 1
  fn.body[1:2] = lifted
  verify(fn, "after bounded impure fallback")

  # 2. Unbounded impure RtCall: cannot use pre-pass or static bound -> returns None cleanly.
  tmp2 = ir.Var("tmp2", BufType(ops.I))
  m_scope2 = ir.Scope("map")
  m_scope2.owned.append(tmp2)
  body2 = [
    ir.Assign(raw, ir.RtCall("impure_count", (i,), ops.I, pure=False)),
    ir.Alloc(tmp2, raw),
    ir.Store(out_buf, i, ops.ZERO),
    ir.ReleaseScope(m_scope2),
  ]
  fn2, m2 = _make_fn_with_map([n], body2, n, i, m_scope2, out_buf)
  assert lift_private_storage(m2, fn2.scope, 4096, {out_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn2)) is None


def test_mutated_buffer_count_falls_back_safely():
  n = ir.Var("n", ops.I)
  rw_buf = ir.Var("rw", BufType(ops.I))
  rw_off = ir.Var("rw_off", ops.I)
  rw_param = ir.ArrayParam(rw_buf, rw_off, (n,), None, writes=True)
  out_buf = ir.Var("out", BufType(ops.I))
  i = ir.Var("i", ops.I)

  # 1. Bounded load from buffer mutated in the map: falls back to static bound (32), no IndexReduce.
  tmp = ir.Var("tmp", BufType(ops.I))
  sz = ir.Var("sz", ops.I)
  m_scope = ir.Scope("map")
  m_scope.owned.append(tmp)
  body = [
    ir.Store(rw_buf, i, ops.iadd(i, ops.ONE)),
    ir.Assign(sz, ops.imin(ir.Load(rw_buf, i), ir.Const(32, ops.I))),
    ir.Alloc(tmp, sz),
    ir.Store(out_buf, i, ops.ZERO),
    ir.ReleaseScope(m_scope),
  ]
  fn, m = _make_fn_with_map([rw_param], body, n, i, m_scope, out_buf)
  lifted = lift_private_storage(
    m, fn.scope, 4096, {out_buf.uid, rw_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn)
  )
  assert lifted is not None
  assert not any(isinstance(s, ir.IndexReduce) for s in lifted)
  fn.body[1:2] = lifted
  verify(fn, "after mutated buffer bounded fallback")

  # 2. Unbounded load from buffer mutated in the map: returns None cleanly.
  tmp2 = ir.Var("tmp2", BufType(ops.I))
  m_scope2 = ir.Scope("map")
  m_scope2.owned.append(tmp2)
  body2 = [
    ir.Store(rw_buf, i, ops.iadd(i, ops.ONE)),
    ir.Assign(sz, ir.Load(rw_buf, i)),
    ir.Alloc(tmp2, sz),
    ir.Store(out_buf, i, ops.ZERO),
    ir.ReleaseScope(m_scope2),
  ]
  fn2, m2 = _make_fn_with_map([rw_param], body2, n, i, m_scope2, out_buf)
  assert (
    lift_private_storage(m2, fn2.scope, 4096, {out_buf.uid, rw_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn2))
    is None
  )


def test_inner_loop_and_loop_mutated_counts_do_not_hoist_into_prepass():
  n = ir.Var("n", ops.I)
  lens_buf = ir.Var("lens", BufType(ops.I))
  lens_off = ir.Var("lens_off", ops.I)
  lens_param = ir.ArrayParam(lens_buf, lens_off, (n,), None, writes=False)
  out_buf = ir.Var("out", BufType(ops.I))
  i, t = ir.Var("i", ops.I), ir.Var("t", ops.I)

  # 1. Inner-loop induction variable in Alloc count -> cannot hoist into outer pre-pass.
  tmp1 = ir.Var("tmp1", BufType(ops.I))
  m_scope1 = ir.Scope("map")
  l_scope1 = ir.Scope("loop", m_scope1)
  l_scope1.owned.append(tmp1)
  body1 = [
    ir.ForRange(
      t,
      ops.ZERO,
      ir.Const(4, ops.I),
      ops.ONE,
      [ir.Alloc(tmp1, ops.iadd(t, ops.ONE)), ir.ReleaseScope(l_scope1)],
      l_scope1,
    ),
    ir.Store(out_buf, i, ops.ZERO),
    ir.ReleaseScope(m_scope1),
  ]
  fn1, m1 = _make_fn_with_map([lens_param], body1, n, i, m_scope1, out_buf)
  assert (
    lift_private_storage(m1, fn1.scope, 4096, {out_buf.uid, lens_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn1))
    is None
  )

  # 2. Pre-loop variable mutated inside inner loop -> must NOT hoist stale initial value.
  tmp2 = ir.Var("tmp2", BufType(ops.I))
  cur = ir.Var("cur", ops.I)
  m_scope2 = ir.Scope("map")
  l_scope2 = ir.Scope("loop", m_scope2)
  l_scope2.owned.append(tmp2)
  body2 = [
    ir.Assign(cur, ir.Load(lens_buf, i)),
    ir.ForRange(
      t,
      ops.ZERO,
      ir.Const(3, ops.I),
      ops.ONE,
      [ir.Alloc(tmp2, cur), ir.Assign(cur, ops.imul(cur, ir.Const(2, ops.I))), ir.ReleaseScope(l_scope2)],
      l_scope2,
    ),
    ir.Store(out_buf, i, cur),
    ir.ReleaseScope(m_scope2),
  ]
  fn2, m2 = _make_fn_with_map([lens_param], body2, n, i, m_scope2, out_buf)
  assert (
    lift_private_storage(m2, fn2.scope, 4096, {out_buf.uid, lens_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn2))
    is None
  )


def test_negative_lane_count_is_clamped_nonnegative_in_prepass():
  n = ir.Var("n", ops.I)
  a_buf, a_off = ir.Var("a", BufType(ops.I)), ir.Var("a_off", ops.I)
  b_buf, b_off = ir.Var("b", BufType(ops.I)), ir.Var("b_off", ops.I)
  a_param = ir.ArrayParam(a_buf, a_off, (n,), None, writes=False)
  b_param = ir.ArrayParam(b_buf, b_off, (n,), None, writes=False)
  out_buf = ir.Var("out", BufType(ops.I))
  i = ir.Var("i", ops.I)
  diff = ir.Var("diff", ops.I)
  tmp = ir.Var("tmp", BufType(ops.I))
  m_scope = ir.Scope("map")
  m_scope.owned.append(tmp)
  body = [
    ir.Assign(diff, ops.isub(ir.Load(a_buf, i), ir.Load(b_buf, i))),
    ir.Alloc(tmp, diff),
    ir.Store(out_buf, i, ops.ZERO),
    ir.ReleaseScope(m_scope),
  ]
  fn, m = _make_fn_with_map([a_param, b_param], body, n, i, m_scope, out_buf)
  lifted = lift_private_storage(
    m, fn.scope, 4096, {out_buf.uid, a_buf.uid, b_buf.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn)
  )
  assert lifted is not None
  reduces = [s for s in lifted if isinstance(s, ir.IndexReduce)]
  assert len(reduces) == 1
  pre = reduces[0]
  assert pre.folds[0].op == "max"
  assert isinstance(pre.folds[0].init, ir.Const) and pre.folds[0].init.value == 0
  # Slot starts at 0 and updates with max(slot, diff), clamping negative lane counts to >= 0.
  slot_init = [s for s in pre.body if isinstance(s, ir.Assign) and s.var is pre.folds[0].value]
  assert any(isinstance(s.value, ir.Const) and s.value.value == 0 for s in slot_init)
  assert any(isinstance(s.value, ir.Prim) and s.value.op == "max" for s in slot_init)
  fn.body[1:2] = lifted
  verify(fn, "after negative count prepass")


def test_wrapping_multiply_not_factored_outside_max_prepass():
  """Regression test for PR #267 P1 finding: ``2 * base`` in wrapping int64 arithmetic
  must be reduced inside ``max(0, 2 * base)`` rather than factored as ``2 * max(0, base)``.

  For ``base = [-2**63 + 1, -2**63 + 2]``, the actual allocation counts are ``[2, 4]``,
  so the sizing pre-pass must produce stride ``4`` (not ``0``).
  """
  import ctypes

  from parakeet.backends.c import CModule
  from parakeet.transforms import lowering

  n = ir.Var("n", ops.I)
  lens_buf, lens_off = ir.Var("lengths", BufType(ops.I)), ir.Var("lengths_off", ops.I)
  lens_param = ir.ArrayParam(lens_buf, lens_off, (n,), None, writes=False)
  out_buf = ir.Var("out", BufType(ops.I))
  i = ir.Var("i", ops.I)
  base = ir.Var("base", ops.I)
  count = ir.Var("count", ops.I)
  tmp = ir.Var("tmp", BufType(ops.I))
  m_scope = ir.Scope("map")
  m_scope.owned.append(tmp)
  body = [
    ir.Assign(base, ir.Load(lens_buf, ops.iadd(lens_off, i))),
    ir.Assign(count, ops.imul(ir.Const(2, ops.I), base)),
    ir.Alloc(tmp, count),
    ir.Store(out_buf, i, count),
    ir.ReleaseScope(m_scope),
  ]
  fn, m = _make_fn_with_map([lens_param], body, n, i, m_scope, out_buf)
  verify(fn, "before wrapping multiply workspace lifting")

  lifted = lift_private_storage(
    m, fn.scope, 4096, {out_buf.uid, lens_buf.uid, lens_off.uid, n.uid}, {n.uid}, info=BufferInfo.analyze(fn)
  )
  assert lifted is not None
  reduces = [s for s in lifted if isinstance(s, ir.IndexReduce)]
  assert len(reduces) == 1
  pre = reduces[0]
  assert len(pre.folds) == 1
  # Verify full transformed function passes IR verification.
  fn.body[1:2] = lifted
  verify(fn, "after wrapping multiply workspace lifting")

  # Extract the stride expression used in Alloc(scratch, stride * extent) and evaluate the
  # sizing pre-pass alone via CModule on wrapping int64 inputs [-2**63 + 1, -2**63 + 2].
  for_stmt = next(s for s in lifted if isinstance(s, ir.ForRange))
  scratch_alloc = next(s for s in for_stmt.body if isinstance(s, ir.Alloc))
  assert isinstance(scratch_alloc.count, ir.Prim) and scratch_alloc.count.op == "mul"
  stride_expr = scratch_alloc.count.args[0]

  pre_stmts = lifted[: lifted.index(for_stmt)]
  stride_var = ir.Var("computed_stride", ops.I)
  eval_scope = ir.Scope("function")
  pre_only = ir.Function(
    name="eval_wrapping_prepass",
    params=[lens_param],
    body=[*pre_stmts, ir.Assign(stride_var, stride_expr)],
    results=[stride_var],
    scope=eval_scope,
  )
  verify(pre_only, "pre-pass only before lowering")
  lowering.lower(pre_only, target=None, tiling=False)
  verify(pre_only, "pre-pass only after lowering")

  backend = par.api.get_backend("c")
  mod = CModule(pre_only, None)
  lengths = np.array([-(1 << 63) + 1, -(1 << 63) + 2], dtype=np.int64)
  ia = [*backend.header(), lengths.ctypes.data, lengths.nbytes, 0, len(lengths)]
  ia_arr = (ctypes.c_int64 * max(len(ia), mod.n_ia))(*ia)
  fa_arr = (ctypes.c_double * max(1, mod.n_fa))()
  out_i = (ctypes.c_int64 * mod.n_io)()
  out_f = (ctypes.c_double * mod.n_fo)()
  eo = (ctypes.c_int64 * 5)()
  rc = mod.entry(ia_arr, fa_arr, out_i, out_f, eo)
  assert rc == 0, f"pre-pass execution failed with rc={rc}, eo={list(eo)}"
  assert int(out_i[0]) == 4, f"expected wrapped stride 4, got {int(out_i[0])}"
