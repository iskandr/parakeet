"""Tests for Wave 5B (issue #249):

1. CPU BLAS GEMM lowering moved out of frontend (``numpy_lib.py``) into
   backend lowering (``lowering.py``), unlocking middle-end algebraic/fusion/
   reassociation passes on CPU while keeping zero-overhead BLAS dispatch.
2. Removal of duplicated ``_semiring_neutral`` table in ``index_network.py``
   in favor of ``infer_semiring_ir``, plus generalized selective/idempotent
   carried-witness recognition via ``analyze_combiner_ir``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as par
from parakeet.backends import blas as parakeet_blas
from parakeet.ndtypes import Bool, BufType, Float32, Float64, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import index_network, verify
from parakeet.transforms.lowering import row_major_index

HAS_BLAS = parakeet_blas.available()
REQUIRES_BLAS = pytest.mark.skipif(not HAS_BLAS, reason="CPU BLAS library not available")


# ---------------------------------------------------------------------------
# JIT test kernels
# ---------------------------------------------------------------------------


@par.jit
def _mm(a, b):
  return a @ b


@par.jit
def _mm_at_b(a, b):
  return a.T @ b


@par.jit
def _mm_a_bt(a, b):
  return a @ b.T


@par.jit
def _mm_at_bt(a, b):
  return a.T @ b.T


@par.jit
def _mv(a, v):
  return a @ v


@par.jit
def _vm(v, b):
  return v @ b


@par.jit
def _at_v(a, v):
  return a.T @ v


@par.jit
def _v_bt(v, b):
  return v @ b.T


@par.jit
def _mm_bias(a, b, bias):
  return a @ b + bias


@par.jit
def _mm_tanh_bias(a, b, bias):
  return np.tanh(a @ b + bias)


@par.jit
def _mm_scaled(a, b, alpha):
  return alpha * (a @ b)


@par.jit
def _mm_gt_zero(a, b):
  return (a @ b) > np.float32(0.0)


@par.jit
def _mm_sum_axis1(a, b):
  return np.sum(a @ b, axis=1)


@par.jit
def _mm_sum_axis0(a, b):
  return np.sum(a @ b, axis=0)


@par.jit
def _mm_chain_vec(a, b, v):
  return (a @ b) @ v


@par.jit
def _mm_chain_3(a, b, c):
  return (a @ b) @ c


@par.jit
def _mm_seq_loop(x, w):
  out = x
  for _ in range(3):
    out = out @ w
  return out


@par.jit
def _mm_in_par_each(xs, w):
  return par.each(lambda m: m @ w, xs)


@par.jit
def _mm_self(a):
  return a @ a.T


@par.jit
def _mm_explicit_loops(x, y, z):
  m, d = x.shape
  n = y.shape[1]
  for i in range(m):
    for j in range(n):
      total = 0.0
      for k in range(d):
        total += x[i, k] * y[k, j]
      z[i, j] = total
  return z


@par.jit
def _loop_lifted_ce_row_matmul(h, w, targets):
  total = np.float32(0.0)
  for i in range(len(targets)):
    logits = h[i] @ w
    z = logits - np.max(logits)
    total += np.log(np.sum(np.exp(z))) - z[targets[i]]
  return total / np.float32(len(targets))


def _has_rt_gemm(fn_ir: ir.Function) -> bool:
  return any(
    isinstance(e, ir.RtCall) and e.name == "gemm"
    for s in ir.walk_stmts(fn_ir.body)
    for expr in ir.stmt_exprs(s)
    for e in ir.walk_expr(expr)
  )


# ---------------------------------------------------------------------------
# 1. CPU BLAS GEMM backend lowering tests
# ---------------------------------------------------------------------------


@REQUIRES_BLAS
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_blas_2d_and_transposed_dispatch(dtype):
  """A @ B, A.T @ B, A @ B.T, A.T @ B.T lower to pure IndexMap before lowering
  and dispatch directly to @gemm in backend lowering without transpose copies."""
  rng = np.random.default_rng(11)
  a = rng.standard_normal((24, 32)).astype(dtype)
  b = rng.standard_normal((32, 20)).astype(dtype)
  at = rng.standard_normal((32, 24)).astype(dtype)
  bt = rng.standard_normal((20, 32)).astype(dtype)
  tol = 1e-4 if dtype is np.float32 else 1e-11

  with par.options(backend="multicore", blas=True, verify=True):
    for fn, args in (
      (_mm, (a, b)),
      (_mm_at_b, (at, b)),
      (_mm_a_bt, (a, bt)),
      (_mm_at_bt, (at, bt)),
    ):
      before_has_gemm = []

      def _trace(stage, f, _acc=before_has_gemm):
        if stage == "before passes":
          _acc.append(_has_rt_gemm(f))

      fn.trace_passes(*args, _backend="multicore", _trace=_trace)
      assert before_has_gemm == [False], f"{fn.__name__} prematurely emitted @gemm in frontend"

      spec = fn.specialize(*args)
      assert "@gemm(" in str(spec.ir), f"{fn.__name__} did not lower to CPU @gemm"
      got = fn(*args)
      ref = fn.fn(*args)
      np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)


@REQUIRES_BLAS
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cpu_blas_matvec_and_vecmat(dtype):
  rng = np.random.default_rng(19)
  a = rng.standard_normal((28, 36)).astype(dtype)
  at = rng.standard_normal((36, 28)).astype(dtype)
  b = rng.standard_normal((36, 22)).astype(dtype)
  bt = rng.standard_normal((22, 36)).astype(dtype)
  v = rng.standard_normal((36,)).astype(dtype)
  tol = 1e-4 if dtype is np.float32 else 1e-11

  with par.options(backend="multicore", blas=True, verify=True):
    for fn, args in ((_mv, (a, v)), (_vm, (v, b)), (_at_v, (at, v)), (_v_bt, (v, bt))):
      spec = fn.specialize(*args)
      assert "@gemm(" in str(spec.ir), f"{fn.__name__} did not lower to CPU @gemm"
      np.testing.assert_allclose(fn(*args), fn.fn(*args), rtol=tol, atol=tol)


@REQUIRES_BLAS
def test_cpu_blas_batched_3d_and_4d():
  rng = np.random.default_rng(29)
  a3 = rng.standard_normal((4, 16, 24)).astype(np.float32)
  b3 = rng.standard_normal((4, 24, 18)).astype(np.float32)
  b3_bcast = rng.standard_normal((1, 24, 18)).astype(np.float32)
  a4 = rng.standard_normal((2, 3, 12, 16)).astype(np.float64)
  b4 = rng.standard_normal((2, 3, 16, 10)).astype(np.float64)

  with par.options(backend="multicore", blas=True, verify=True):
    for a, b, tol in ((a3, b3, 1e-4), (a3, b3_bcast, 1e-4), (a4, b4, 1e-11)):
      spec = _mm.specialize(a, b)
      assert "@gemm(" in str(spec.ir)
      np.testing.assert_allclose(_mm(a, b), a @ b, rtol=tol, atol=tol)


@REQUIRES_BLAS
def test_cpu_blas_fused_epilogues():
  """Fused bias/activation/scaling/predicate epilogues still dispatch the contraction to BLAS."""
  rng = np.random.default_rng(37)
  a = rng.standard_normal((32, 48)).astype(np.float32)
  b = rng.standard_normal((48, 28)).astype(np.float32)
  bias = rng.standard_normal((28,)).astype(np.float32)

  with par.options(backend="multicore", blas=True, verify=True):
    for fn, args in (
      (_mm_bias, (a, b, bias)),
      (_mm_tanh_bias, (a, b, bias)),
      (_mm_scaled, (a, b, np.float32(0.25))),
    ):
      spec = fn.specialize(*args)
      assert "@gemm(" in str(spec.ir)
      np.testing.assert_allclose(fn(*args), fn.fn(*args), rtol=1e-4, atol=1e-4)

    # Boolean output dtype exercises temp-buffer epilogue path (cannot overwrite bool buf in-place)
    spec_gt = _mm_gt_zero.specialize(a, b)
    assert "@gemm(" in str(spec_gt.ir)
    np.testing.assert_array_equal(_mm_gt_zero(a, b), _mm_gt_zero.fn(a, b))


@REQUIRES_BLAS
def test_cpu_blas_middle_end_pushdown_and_reassociation():
  """Because a @ b stays an IndexMap(IndexReduce) through middle-end passes,
  sum(A @ B, axis=1) pushes the sum down to O(NK + MK) and (A @ B) @ v
  reassociates to A @ (B @ v) on CPU even with blas=True."""
  rng = np.random.default_rng(43)
  a = rng.standard_normal((40, 32)).astype(np.float32)
  b = rng.standard_normal((32, 48)).astype(np.float32)
  v = rng.standard_normal((48,)).astype(np.float32)

  with par.options(backend="multicore", blas=True, verify=True):
    # 1. sum(A @ B, axis=1) -> A @ sum(B, axis=1), zero O(M*N) alloc!
    spec1 = _mm_sum_axis1.specialize(a, b)
    ir1 = str(spec1.ir)
    assert "marg_" in ir1 or "@gemm(" in ir1
    assert "@gemm(" in ir1
    # Ensure no M*N buffer was allocated for the intermediate product
    assert "alloc(float32, count_" not in ir1
    np.testing.assert_allclose(_mm_sum_axis1(a, b), _mm_sum_axis1.fn(a, b), rtol=1e-4, atol=1e-4)

    # 2. sum(A @ B, axis=0) -> sum(A, axis=0) @ B
    spec0 = _mm_sum_axis0.specialize(a, b)
    assert "@gemm(" in str(spec0.ir)
    np.testing.assert_allclose(_mm_sum_axis0(a, b), _mm_sum_axis0.fn(a, b), rtol=1e-4, atol=1e-4)

    # 3. (A @ B) @ v -> A @ (B @ v) with OrderGuard and two BLAS calls
    spec_v = _mm_chain_vec.specialize(a, b, v)
    assert spec_v.function.order_guards
    assert str(spec_v.ir).count("@gemm(") == 2
    np.testing.assert_allclose(_mm_chain_vec(a, b, v), _mm_chain_vec.fn(a, b, v), rtol=1e-4, atol=1e-4)

    # 4. (A @ B) @ C with skewed dims chooses optimal tree and dispatches products to BLAS
    x = rng.standard_normal((32, 8)).astype(np.float32)
    y = rng.standard_normal((8, 64)).astype(np.float32)
    z = rng.standard_normal((64, 6)).astype(np.float32)
    spec_3 = _mm_chain_3.specialize(x, y, z)
    assert any(g.chosen == (0, (1, 2)) for g in spec_3.function.order_guards)
    assert str(spec_3.ir).count("@gemm(") >= 2
    np.testing.assert_allclose(_mm_chain_3(x, y, z), _mm_chain_3.fn(x, y, z), rtol=1e-4, atol=1e-4)


@REQUIRES_BLAS
def test_cpu_blas_options_toggle_and_tiling_off():
  """par.options(blas=False) cleanly disables @gemm; tiling=False with blas=True still uses @gemm."""
  rng = np.random.default_rng(53)
  a = rng.standard_normal((24, 28)).astype(np.float32)
  b = rng.standard_normal((28, 20)).astype(np.float32)

  with par.options(backend="multicore", blas=False, verify=True):
    spec_off = _mm.specialize(a, b)
    assert "@gemm(" not in str(spec_off.ir)
    got_off = _mm(a, b)

  with par.options(backend="multicore", blas=True, tiling=False, verify=True):
    spec_notile = _mm.specialize(a, b)
    assert "@gemm(" in str(spec_notile.ir)
    got_notile = _mm(a, b)

  np.testing.assert_allclose(got_off, a @ b, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_notile, a @ b, rtol=1e-4, atol=1e-4)


@REQUIRES_BLAS
def test_cpu_blas_edge_cases_strides_empty_loops_and_autodiff():
  """Verify sliced/reversed/strided/empty/self-aliasing/loop/parfor/autodiff edge cases."""
  rng = np.random.default_rng(61)
  a = rng.standard_normal((20, 24)).astype(np.float32)
  b = rng.standard_normal((24, 18)).astype(np.float32)

  with par.options(backend="multicore", blas=True, verify=True):
    # Column-sliced (non-contiguous ld >= cols)
    a_slice = a[:, :16]
    b_slice = b[:16, :12]
    np.testing.assert_allclose(_mm(a_slice, b_slice), a_slice @ b_slice, rtol=1e-4, atol=1e-4)

    # Reversed rows/cols (negative strides) & strided ::2
    a_rev = a[::-1, :]
    b_rev = b[:, ::-1]
    np.testing.assert_allclose(_mm(a_rev, b_rev), a_rev @ b_rev, rtol=1e-4, atol=1e-4)
    a_step = a[::2, ::2]
    b_step = b[::2, ::2]
    np.testing.assert_allclose(_mm(a_step, b_step), a_step @ b_step, rtol=1e-4, atol=1e-4)

    # Broadcast 0-stride view
    row = rng.standard_normal((1, 24)).astype(np.float32)
    a_bcast = np.broadcast_to(row, (10, 24))
    np.testing.assert_allclose(_mm(a_bcast, b), a_bcast @ b, rtol=1e-4, atol=1e-4)

    # Empty dimensions (M=0, N=0, K=0) and 1xK @ Kx1
    for m, k, n in ((0, 8, 6), (6, 8, 0), (6, 0, 5), (1, 12, 1)):
      ea = rng.standard_normal((m, k)).astype(np.float32)
      eb = rng.standard_normal((k, n)).astype(np.float32)
      np.testing.assert_allclose(_mm(ea, eb), ea @ eb, rtol=1e-4, atol=1e-4)

    # Self-aliasing operands A @ A.T
    np.testing.assert_allclose(_mm_self(a), a @ a.T, rtol=1e-4, atol=1e-4)

    # Inside sequential loop -> DOES dispatch to @gemm
    w = rng.standard_normal((16, 16)).astype(np.float32) * np.float32(0.2)
    x = rng.standard_normal((12, 16)).astype(np.float32)
    spec_loop = _mm_seq_loop.specialize(x, w)
    assert "@gemm(" in str(spec_loop.ir)
    np.testing.assert_allclose(_mm_seq_loop(x, w), _mm_seq_loop.fn(x, w), rtol=1e-4, atol=1e-4)

    # Inside par.each -> must NOT nest @gemm inside ParLoop
    xs = rng.standard_normal((4, 12, 16)).astype(np.float32)
    spec_par = _mm_in_par_each.specialize(xs, w)
    for st in ir.walk_stmts(spec_par.function.body):
      if isinstance(st, ir.ParLoop):
        assert not any(
          isinstance(e, ir.RtCall) and e.name == "gemm"
          for sub in ir.walk_stmts(st.body)
          for expr in ir.stmt_exprs(sub)
          for e in ir.walk_expr(expr)
        )
    np.testing.assert_allclose(_mm_in_par_each(xs, w), xs @ w, rtol=1e-4, atol=1e-4)

    # Autodiff (value_and_grad + jvp)
    def loss_fn(p, q):
      return np.sum((p @ q) ** 2)

    vg = par.value_and_grad(loss_fn, argnum=(0, 1))
    val_b, (ga_b, gb_b) = vg(a, b)
    _, jvp_b = par.jvp(loss_fn, (a, b), (a * np.float32(0.1), b * np.float32(0.1)))

    # Regression: loop-lifted 3-nested matmul defines k_dim inside map body (must lift cleanly)
    z_out = np.zeros((a.shape[0], b.shape[1]), dtype=np.float64)
    got_loop = _mm_explicit_loops(a.astype(np.float64), b.astype(np.float64), z_out)
    np.testing.assert_allclose(got_loop, a.astype(np.float64) @ b.astype(np.float64), rtol=1e-11, atol=1e-11)

    # Regression: loop-lifted reduction allocating a row matmul buffer read in fold.value
    # (must not release loop-owned buffer before evaluating fold.value)
    h_ce = rng.standard_normal((64, 32)).astype(np.float32) * np.float32(0.2)
    w_ce = rng.standard_normal((32, 128)).astype(np.float32) * np.float32(0.2)
    tgt_ce = rng.integers(0, 128, size=(64,), dtype=np.int64)
    ref_ce = float(_loop_lifted_ce_row_matmul.fn(h_ce, w_ce, tgt_ce))
    got_ce = float(_loop_lifted_ce_row_matmul(h_ce, w_ce, tgt_ce))
    np.testing.assert_allclose(got_ce, ref_ce, rtol=1e-4, atol=1e-4)

  with par.options(backend="multicore", blas=False, verify=True):
    val_r, (ga_r, gb_r) = vg(a, b)
    _, jvp_r = par.jvp(loss_fn, (a, b), (a * np.float32(0.1), b * np.float32(0.1)))

  np.testing.assert_allclose(float(val_b), float(val_r), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(ga_b, ga_r, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gb_b, gb_r, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(float(jvp_b), float(jvp_r), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(os.name != "posix", reason="CUDA simulator requires POSIX toolchain")
def test_cpu_blas_never_emitted_on_gpu_target(monkeypatch):
  """Even when config.blas=True, GPU compilation must never emit CPU @gemm."""
  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  rng = np.random.default_rng(71)
  a = rng.standard_normal((32, 32)).astype(np.float32)
  b = rng.standard_normal((32, 32)).astype(np.float32)

  with par.options(backend="cuda", blas=True, device_threshold=1, verify=True):
    spec = _mm.specialize(a, b, _backend="cuda")
    assert "@gemm(" not in str(spec.ir)
    np.testing.assert_allclose(_mm(a, b), a @ b, rtol=1e-3, atol=1e-3)


def test_interchanged_gemm_rejects_mutated_accumulator_addressing(monkeypatch):
  """_match_gemm_interchanged_if must verify accumulator lane addressing and loop bounds/steps;
  mutating init store, update store, update load, epilogue read, or loop step must return None."""
  import copy

  from parakeet.transforms import lowering
  from parakeet.transforms.analysis import BufferInfo, IndexFacts

  # Force blas.available() -> True during compile-only trace_passes so platforms without
  # BLAS (such as Windows CI) still elaborate the non-copied interchanged A.T @ B IR.
  monkeypatch.setattr(parakeet_blas, "available", lambda: True)

  rng = np.random.default_rng(79)
  at = rng.standard_normal((32, 64)).astype(np.float64)
  b = rng.standard_normal((32, 48)).astype(np.float64)

  captured: list[ir.Function] = []

  def _capture_schedule(stage, fn_ir):
    if stage == "schedule":
      captured.append(copy.deepcopy(fn_ir))

  with par.options(backend="multicore", blas=True, verify=True):
    _mm_at_b.trace_passes(at, b, _backend="multicore", _trace=_capture_schedule)

  assert len(captured) == 1
  base_fn = captured[0]

  def _find_interchanged_if(fn_ir: ir.Function) -> ir.If:
    ifs = [st for st in fn_ir.body if isinstance(st, ir.If)]
    assert len(ifs) == 1
    return ifs[0]

  def _run_matcher(fn_ir: ir.Function):
    ctx = lowering._BlasCtx(True, BufferInfo.analyze(fn_ir), IndexFacts.from_function(fn_ir))
    return lowering._match_gemm_interchanged_if(_find_interchanged_if(fn_ir), lowering.pure_defs(fn_ir.body), ctx)

  # Baseline: unmutated interchanged A.T @ B matches cleanly
  assert _run_matcher(copy.deepcopy(base_fn)) is not None

  def _get_loops(fn_ir: ir.Function):
    if_st = _find_interchanged_if(fn_ir)
    pl = if_st.then[2]
    assert isinstance(pl, ir.ParLoop)
    tile_loop = [t for t in pl.body if isinstance(t, ir.ForRange)][0]
    init_loop, k_loop, ep_loop = tile_loop.body[-3], tile_loop.body[-2], tile_loop.body[-1]
    step_loop = k_loop.body[0]
    return init_loop, k_loop, step_loop, ep_loop

  # 1. Mutate update store index: tile_acc[base + t] -> tile_acc[0]
  fn_upd_st = copy.deepcopy(base_fn)
  _, _, step_lp, _ = _get_loops(fn_upd_st)
  orig_st = step_lp.body[-1]
  step_lp.body[-1] = ir.Store(orig_st.buf, ops.ZERO, orig_st.value, orig_st.atomic)
  assert _run_matcher(fn_upd_st) is None

  # 2. Mutate update load index: tile_acc[base + t] -> tile_acc[0]
  fn_upd_ld = copy.deepcopy(base_fn)
  _, _, step_lp, _ = _get_loops(fn_upd_ld)
  orig_st = step_lp.body[-1]
  upd = orig_st.value
  assert isinstance(upd, ir.Prim) and upd.op == "add"
  bad_args = tuple(
    ir.Load(arg.buf, ops.ZERO) if isinstance(arg, ir.Load) and arg.buf is orig_st.buf else arg for arg in upd.args
  )
  step_lp.body[-1] = ir.Store(orig_st.buf, orig_st.index, ir.Prim("add", bad_args, upd.type), orig_st.atomic)
  assert _run_matcher(fn_upd_ld) is None

  # 3. Mutate init store index: tile_acc[base + t] -> tile_acc[0]
  fn_init = copy.deepcopy(base_fn)
  init_lp, _, _, _ = _get_loops(fn_init)
  ist = init_lp.body[0]
  init_lp.body[0] = ir.Store(ist.buf, ops.ZERO, ist.value, ist.atomic)
  assert _run_matcher(fn_init) is None

  # 4. Mutate epilogue read index: tile_acc[base + t] -> tile_acc[0]
  fn_ep = copy.deepcopy(base_fn)
  _, _, _, ep_lp = _get_loops(fn_ep)
  est = ep_lp.body[0]
  assert isinstance(est, ir.Assign) and isinstance(est.value, ir.Load)
  ep_lp.body[0] = ir.Assign(est.var, ir.Load(est.value.buf, ops.ZERO))
  assert _run_matcher(fn_ep) is None

  # 5. Mutate step_loop step from 1 to 2
  fn_step = copy.deepcopy(base_fn)
  _, _, step_lp, _ = _get_loops(fn_step)
  step_lp.step = ir.Const(2, ops.I)
  assert _run_matcher(fn_step) is None

  # 6. Mutate init_loop start from 0 to 1
  fn_start = copy.deepcopy(base_fn)
  init_lp, _, _, _ = _get_loops(fn_start)
  init_lp.start = ops.ONE
  assert _run_matcher(fn_start) is None


# ---------------------------------------------------------------------------
# 2. index_network.py semiring inference & generalized carried-witness tests
# ---------------------------------------------------------------------------


def test_semiring_neutral_table_removed():
  """Ensure the duplicated _semiring_neutral table was completely removed from index_network."""
  assert not hasattr(index_network, "_semiring_neutral")


def _make_logaddexp_fold(result: ir.Var, value: ir.Expr, elt, init: ir.Expr | None = None) -> ir.Fold:
  """Build a custom IR fold computing ``logaddexp(a, b) = max(a, b) + log1p(exp(-abs(a - b)))``."""
  fa = ir.Var("la", elt)
  fb = ir.Var("lb", elt)
  m = ir.Var("lm", elt)
  diff = ir.Var("ldiff", elt)
  blk = [
    ir.Assign(m, ops.prim("max", (fa, fb), elt)),
    ir.Assign(diff, ops.prim("abs", (ops.prim("sub", (fa, fb), elt),), elt)),
  ]
  combined = ops.prim(
    "add",
    (m, ops.prim("log1p", (ops.prim("exp", (ops.prim("neg", (diff,), elt),), elt),), elt)),
    elt,
  )
  return ir.Fold(result, value, fa, fb, blk, combined, init, None, None)


def test_custom_logaddexp_plus_semimodule_multi_field():
  """Multi-field semimodule over custom (logaddexp, +) semiring is recognized via
  infer_semiring_ir (with zero hardcoded operator tables) and planned by GVE."""
  fn_scope = ir.Scope("fn")
  ni, nj, nk = ir.Var("ni", ops.I), ir.Var("nj", ops.I), ir.Var("nk", ops.I)
  a_buf = ir.Var("a", BufType(Float64))
  b_buf = ir.Var("b", BufType(Float64))
  p1_buf = ir.Var("p1", BufType(Float64))
  p2_buf = ir.Var("p2", BufType(Float64))
  o1_buf = ir.Var("o1", BufType(Float64))
  o2_buf = ir.Var("o2", BufType(Float64))
  fn_scope.owned.extend([o1_buf, o2_buf])

  m_scope = ir.Scope("loop", fn_scope)
  r_scope = ir.Scope("loop", m_scope)
  vi, vj, vk = ir.Var("i", ops.I), ir.Var("j", ops.I), ir.Var("k", ops.I)
  la = ir.Load(a_buf, row_major_index((vi, vj), (ni, nj)))
  lb = ir.Load(b_buf, row_major_index((vj, vk), (nj, nk)))
  lp1 = ir.Load(p1_buf, vk)
  lp2 = ir.Load(p2_buf, vk)
  shared = ops.prim("add", (la, lb), Float64)
  v1 = ops.prim("add", (shared, lp1), Float64)
  v2 = ops.prim("add", (shared, lp2), Float64)

  r1, r2 = ir.Var("r1", Float64), ir.Var("r2", Float64)
  f1 = _make_logaddexp_fold(r1, v1, Float64, init=ir.Const(float("-inf"), Float64))
  f2 = _make_logaddexp_fold(r2, v2, Float64, init=ir.Const(float("-inf"), Float64))
  red = ir.IndexReduce((nj, nk), (vj, vk), [], [f1, f2], r_scope, m_scope)
  mp = ir.IndexMap(
    (ni,),
    (vi,),
    [red, ir.Store(o1_buf, vi, r1), ir.Store(o2_buf, vi, r2), ir.ReleaseScope(m_scope)],
    m_scope,
  )
  fn = ir.Function(
    "logaddexp_semimodule",
    [
      ir.ArrayParam(a_buf, ir.Var("ao", ops.I), (ni, nj), None),
      ir.ArrayParam(b_buf, ir.Var("bo", ops.I), (nj, nk), None),
      ir.ArrayParam(p1_buf, ir.Var("p1o", ops.I), (nk,), None),
      ir.ArrayParam(p2_buf, ir.Var("p2o", ops.I), (nk,), None),
    ],
    [ir.Alloc(o1_buf, ni), ir.Alloc(o2_buf, ni), mp, ir.Incref(o1_buf), ir.Incref(o2_buf)],
    [
      ir.ArrayResult(o1_buf, ops.ZERO, (ni,), (ops.ONE,), Float64),
      ir.ArrayResult(o2_buf, ops.ZERO, (ni,), (ops.ONE,), Float64),
    ],
    fn_scope,
    dim_samples={ni.uid: 32, nj.uid: 32, nk.uid: 64},
    dim_facts={ni.uid: (0, 0, None), nj.uid: (0, 1, None), nk.uid: (1, 1, None)},
  )
  verify.verify(fn, "before")
  index_network.plan_index_networks(fn, par.config)
  verify.verify(fn, "after")

  # GVE must factor the 3-tensor (logaddexp, +) semimodule into 2 IndexMaps with width=2
  maps = [s for s in fn.body if isinstance(s, ir.IndexMap)]
  assert len(maps) == 2
  assert len(fn.order_guards) == 1
  assert 2 in fn.order_guards[0].network.widths


def _build_carried_fn(
  name: str,
  elt,
  combine_op: str,
  fold_builder,
  init: ir.Expr | None = None,
) -> ir.Function:
  fn_scope = ir.Scope("fn")
  ni, nj, nk = ir.Var("ni", ops.I), ir.Var("nj", ops.I), ir.Var("nk", ops.I)
  a_buf = ir.Var("a", BufType(elt))
  b_buf = ir.Var("b", BufType(elt))
  c_buf = ir.Var("c", BufType(elt))
  out_v = ir.Var("out_v", BufType(elt))
  out_j = ir.Var("out_j", BufType(Int64))
  fn_scope.owned.extend([out_v, out_j])

  m_scope = ir.Scope("loop", fn_scope)
  r_scope = ir.Scope("loop", m_scope)
  vi, vj, vk = ir.Var("i", ops.I), ir.Var("j", ops.I), ir.Var("k", ops.I)
  la = ir.Load(a_buf, row_major_index((vi, vj), (ni, nj)))
  lb = ir.Load(b_buf, row_major_index((vj, vk), (nj, nk)))
  lc = ir.Load(c_buf, vk)
  score = ops.prim(combine_op, (ops.prim(combine_op, (la, lb), elt), lc), elt)

  fold, fres, cres = fold_builder(score, vj, init)
  red = ir.IndexReduce((nj, nk), (vj, vk), [], [fold], r_scope, m_scope)
  mp = ir.IndexMap(
    (ni,),
    (vi,),
    [red, ir.Store(out_v, vi, fres), ir.Store(out_j, vi, cres), ir.ReleaseScope(m_scope)],
    m_scope,
  )
  return ir.Function(
    name,
    [
      ir.ArrayParam(a_buf, ir.Var("ao", ops.I), (ni, nj), None),
      ir.ArrayParam(b_buf, ir.Var("bo", ops.I), (nj, nk), None),
      ir.ArrayParam(c_buf, ir.Var("co", ops.I), (nk,), None),
    ],
    [ir.Alloc(out_v, ni), ir.Alloc(out_j, ni), mp, ir.Incref(out_v), ir.Incref(out_j)],
    [
      ir.ArrayResult(out_v, ops.ZERO, (ni,), (ops.ONE,), elt),
      ir.ArrayResult(out_j, ops.ZERO, (ni,), (ops.ONE,), Int64),
    ],
    fn_scope,
    dim_samples={ni.uid: 32, nj.uid: 32, nk.uid: 64},
    dim_facts={ni.uid: (0, 0, None), nj.uid: (0, 1, None), nk.uid: (1, 1, None)},
  )


def test_carried_equation_generalized_custom_selective_combiners():
  """_carried_equation handles arbitrary associative+idempotent combiners (not just
  hardcoded min/max primitives), including custom fold.combine blocks and boolean
  selective witnesses, while rejecting non-idempotent or carry-dependent combiners."""

  # 1. Custom fold.combine block (`take_b = (isnan(fb) or fb < fa) and not isnan(fa)`, `score = min(fa, fb)`, `fold.op = None`)
  def custom_combine_min(score, vj, init):
    fa, fb, fres = ir.Var("fa", Float32), ir.Var("fb", Float32), ir.Var("fres", Float32)
    ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
    take_b = ir.Var("take_b", Bool)
    better = ops.land(
      ops.lor(ops.prim("lt", (fb, fa), Bool), ops.prim("isnan", (fb,), Bool)),
      ops.lnot(ops.prim("isnan", (fa,), Bool)),
    )
    blk = [ir.Assign(take_b, better)]
    carry = ir.Carry(cres, vj, ca, cb, ops.prim("select", (take_b, cb, ca), Int64))
    fold = ir.Fold(fres, score, fa, fb, blk, ops.prim("min", (fa, fb), Float32), init, None, None, carries=[carry])
    return fold, fres, cres

  fn_sel = _build_carried_fn("custom_combine_min", Float32, "add", custom_combine_min)
  verify.verify(fn_sel, "before")
  index_network.plan_index_networks(fn_sel, par.config)
  verify.verify(fn_sel, "after")
  maps_sel = [s for s in fn_sel.body if isinstance(s, ir.IndexMap)]
  assert len(maps_sel) == 2
  fin_reds = [s for s in maps_sel[1].body if isinstance(s, ir.IndexReduce)]
  assert len(fin_reds) == 1 and len(fin_reds[0].shape) == 1 and len(fin_reds[0].folds[0].carries) == 1
  assert len(fin_reds[0].folds[0].combine) == 1

  # 2. Boolean selective witness: (or, and) semiring with carried first-hit witness `select(a, ca, cb)`
  def bool_or_witness(score, vj, init):
    fa, fb, fres = ir.Var("fa", Bool), ir.Var("fb", Bool), ir.Var("fres", Bool)
    ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
    carry = ir.Carry(cres, vj, ca, cb, ops.prim("select", (fa, ca, cb), Int64))
    fold = ir.Fold(fres, score, fa, fb, [], ops.prim("or", (fa, fb), Bool), init, "or", None, carries=[carry])
    return fold, fres, cres

  fn_bool = _build_carried_fn("bool_or_witness", Bool, "and", bool_or_witness, init=ir.Const(False, Bool))
  verify.verify(fn_bool, "before")
  index_network.plan_index_networks(fn_bool, par.config)
  verify.verify(fn_bool, "after")
  maps_bool = [s for s in fn_bool.body if isinstance(s, ir.IndexMap)]
  assert len(maps_bool) == 2

  # 3. Boolean selective witness: (and, or) semiring with carried first-false witness `select(a, cb, ca)`
  def bool_and_witness(score, vj, init):
    fa, fb, fres = ir.Var("fa", Bool), ir.Var("fb", Bool), ir.Var("fres", Bool)
    ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
    carry = ir.Carry(cres, vj, ca, cb, ops.prim("select", (fa, cb, ca), Int64))
    fold = ir.Fold(fres, score, fa, fb, [], ops.prim("and", (fa, fb), Bool), init, "and", None, carries=[carry])
    return fold, fres, cres

  fn_and = _build_carried_fn("bool_and_witness", Bool, "or", bool_and_witness, init=ir.Const(True, Bool))
  verify.verify(fn_and, "before")
  index_network.plan_index_networks(fn_and, par.config)
  verify.verify(fn_and, "after")
  assert len([s for s in fn_and.body if isinstance(s, ir.IndexMap)]) == 2

  # 4. Negative test: non-idempotent carried combiner `(add, ca + cb)` must be REJECTED
  def non_idempotent_add(score, vj, init):
    fa, fb, fres = ir.Var("fa", Float32), ir.Var("fb", Float32), ir.Var("fres", Float32)
    ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
    carry = ir.Carry(cres, vj, ca, cb, ops.prim("add", (ca, cb), Int64))
    fold = ir.Fold(fres, score, fa, fb, [], ops.prim("add", (fa, fb), Float32), init, "add", None, carries=[carry])
    return fold, fres, cres

  fn_bad = _build_carried_fn("non_idempotent", Float32, "mul", non_idempotent_add, init=ir.Const(0.0, Float32))
  verify.verify(fn_bad, "before")
  index_network.plan_index_networks(fn_bad, par.config)
  verify.verify(fn_bad, "after")
  assert len([s for s in fn_bad.body if isinstance(s, ir.IndexMap)]) == 1

  # 5. Negative test: score depending on carry must be REJECTED
  def carry_dependent_score(score, vj, init):
    fa, fb, fres = ir.Var("fa", Float32), ir.Var("fb", Float32), ir.Var("fres", Float32)
    ca, cb, cres = ir.Var("ca", Int64), ir.Var("cb", Int64), ir.Var("cres", Int64)
    cond = ops.prim("lt", (ca, cb), Bool)
    carry = ir.Carry(cres, vj, ca, cb, ops.prim("min", (ca, cb), Int64))
    fold = ir.Fold(
      fres, score, fa, fb, [], ops.prim("select", (cond, fa, fb), Float32), init, None, None, carries=[carry]
    )
    return fold, fres, cres

  fn_dep = _build_carried_fn("carry_dep", Float32, "add", carry_dependent_score)
  verify.verify(fn_dep, "before")
  index_network.plan_index_networks(fn_dep, par.config)
  verify.verify(fn_dep, "after")
  assert len([s for s in fn_dep.body if isinstance(s, ir.IndexMap)]) == 1
