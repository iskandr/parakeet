"""Regression tests for GitHub #288: Wave 5 (v1.42.0) performance regressions.

Covers all 4 diagnosed regressions:
1. CPU graph message passing (16 features): fancy indexing ``h[src]`` must materialize
   expensive delayed producers (e.g. ``features @ weight``) so CPU BLAS GEMM runs once
   and ``scatter_add`` stays lightweight (``heavy=False``).
2. CPU K-Means Lloyd step (``kmeans_step_loop``): parallel ``IndexReduce`` and nested
   ``IndexMap`` inside sequential loops must guard CPU thread-pool dispatch and heap
   ``partials`` allocation with a runtime work threshold, taking an inline serial path
   for small ``K``/``D``.
3. CPU ``float16``/``bfloat16`` dense and batched products: CPU BLAS GEMM lowering must
   match low-precision operands widened via ``Cast(Load(...), Float32)`` and dispatch
   ``@gemm`` after contiguous widening.
4. CUDA RNA-seq transcript quantification (``rnaseq_quant_kmer_em_rolling``): ``schedule``
   must propagate dominating constant upper bounds from ``Check`` and ``if (n > 0): check(n <= C)``
   guards so tiny inner EM reductions/scatters stay serial instead of launching thousands
   of CUDA kernels inside the equivalence-class loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import parakeet as par
from parakeet.syntax import ir
from parakeet.transforms import schedule


def _has_rtcall(fn: ir.Function, name: str) -> bool:
  return any(
    isinstance(e, ir.RtCall) and e.name == name
    for st in ir.walk_stmts(fn.body)
    for expr in ir.stmt_exprs(st)
    for e in ir.walk_expr(expr)
  )


# ---------------------------------------------------------------------------
# 1. CPU Graph message passing (16 features)
# ---------------------------------------------------------------------------


def test_issue288_graph_message_passing_uses_blas_and_lightweight_scatter():
  """``message_sum`` materializes ``features @ weight`` via BLAS and keeps scatter ``heavy=False``."""
  from parakeet.atomistic import message_sum

  @dataclass(eq=False)
  class Graph:
    __parakeet_record__ = True
    edge_index: object

  rng = np.random.default_rng(167)
  n_nodes, n_edges, feat = 256, 1024, 16
  src = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  dst = rng.integers(0, n_nodes, size=n_edges, dtype=np.int64)
  graph = Graph(np.stack([src, dst]))
  x = rng.standard_normal((n_nodes, feat)).astype(np.float32)
  weight = rng.standard_normal((feat, feat)).astype(np.float32)

  mapped = x @ weight
  expected = np.zeros_like(mapped)
  np.add.at(expected, dst, mapped[src])

  with par.options(backend="multicore", num_threads=4, verify=True, blas=True):
    fn = par.jit(message_sum)
    spec = fn.specialize(graph, x, weight)
    out = fn(graph, x, weight)

  np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)

  from parakeet.backends import blas as _blas

  if _blas.available():
    assert _has_rtcall(spec.function, "gemm"), f"Expected CPU BLAS @gemm in message_sum IR:\n{spec.ir}"

  scatter_loops = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.ParLoop) and st.kind == "reduce"]
  assert scatter_loops, "Expected parallel scatter ParLoop in message_sum"
  assert all(not pl.heavy for pl in scatter_loops), (
    f"Scatter ParLoop should have heavy=False (matmul must not fuse into gather/scatter):\n{spec.ir}"
  )


def test_issue288_cheap_delayed_base_still_fuses_into_gather():
  """Cheap delayed bases (e.g. ``x + 1``) still fuse directly into fancy indexing without extra alloc."""

  @par.jit
  def gather_plus_one(x, idx):
    y = x + np.float32(1.0)
    return y[idx]

  rng = np.random.default_rng(7)
  x = rng.standard_normal(128).astype(np.float32)
  idx = rng.integers(0, 128, size=64, dtype=np.int64)
  with par.options(backend="multicore", num_threads=2, verify=True):
    spec = gather_plus_one.specialize(x, idx)
    out = gather_plus_one(x, idx)
  np.testing.assert_allclose(out, x[idx] + np.float32(1.0), rtol=1e-6, atol=1e-6)
  allocs = [st for st in ir.walk_stmts(spec.function.body) if isinstance(st, ir.Alloc)]
  assert len(allocs) == 1, f"Expected single output alloc (fused x+1 gather), got {len(allocs)}:\n{spec.ir}"


# ---------------------------------------------------------------------------
# 2. CPU K-Means Lloyd Step (loop, 1T)
# ---------------------------------------------------------------------------


def test_issue288_kmeans_step_loop_guards_nested_parallel_dispatch():
  """Inner K/D reductions and maps inside ``kmeans_step_loop`` have inline serial fast paths."""
  from benchmarks.scientific_suite import kmeans_step_loop

  rng = np.random.default_rng(0)
  pts = rng.standard_normal((1024, 32)).astype(np.float32)
  cents = pts[:64].copy()

  # Reference
  d2 = np.sum((pts[:, None, :] - cents[None, :, :]) ** 2, axis=2)
  lbl = np.argmin(d2, axis=1)
  ref_cnt = np.bincount(lbl, minlength=64).astype(np.float32)
  ref_sum = np.zeros_like(cents)
  np.add.at(ref_sum, lbl, pts)
  ref = ref_sum / np.maximum(ref_cnt[:, None], np.float32(1.0))

  with par.options(backend="multicore", num_threads=4, verify=True):
    spec = kmeans_step_loop.specialize(pts, cents)
    out = kmeans_step_loop(pts, cents)

  np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)

  # Find the outer `for i in range(n)` loop
  outer_fors = [st for st in spec.function.body if isinstance(st, ir.ForRange)]
  assert outer_fors, f"Expected outer ForRange in kmeans_step_loop:\n{spec.ir}"
  outer_for = outer_fors[0]

  # Every ParLoop nested inside the outer sequential ForRange must be guarded by an If
  # whose orelse branch contains a serial ForRange with zero Alloc/ParLoop statements.
  def _check_guarded_parloops(stmts: list[ir.Stmt], inside_guard_then: bool = False) -> int:
    count = 0
    for st in stmts:
      if isinstance(st, ir.ParLoop):
        assert inside_guard_then, f"Unguarded ParLoop inside outer sequential ForRange:\n{spec.ir}"
        count += 1
      elif isinstance(st, ir.If):
        has_par_then = any(isinstance(x, ir.ParLoop) for x in ir.walk_stmts(st.then))
        if has_par_then and st.orelse:
          assert not any(isinstance(x, (ir.ParLoop, ir.Alloc)) for x in ir.walk_stmts(st.orelse)), (
            f"Serial fallback branch must not allocate or launch ParLoop:\n{spec.ir}"
          )
          assert any(isinstance(x, ir.ForRange) for x in ir.walk_stmts(st.orelse)), (
            f"Expected inline serial ForRange fallback:\n{spec.ir}"
          )
          count += _check_guarded_parloops(st.then, inside_guard_then=True)
        else:
          count += _check_guarded_parloops(st.then, inside_guard_then)
          count += _check_guarded_parloops(st.orelse, inside_guard_then)
      else:
        for sub in ir.sub_blocks(st):
          count += _check_guarded_parloops(sub, inside_guard_then)
    return count

  n_guarded = _check_guarded_parloops(outer_for.body)
  assert n_guarded >= 2, f"Expected guarded ParLoops inside outer ForRange, got {n_guarded}"


def test_issue288_unseeded_reduce_empty_check_preserved():
  """Empty-sequence ValueError is preserved when CPU parallel reduce has runtime threshold guard."""

  @par.jit
  def argmin_1d(x):
    return np.argmin(x)

  with par.options(backend="multicore", num_threads=4, verify=True):
    assert int(argmin_1d(np.array([3.0, 1.0, 2.0], dtype=np.float32))) == 1
    big = np.arange(4096, dtype=np.float32)
    big[3333] = -5.0
    assert int(argmin_1d(big)) == 3333
    with pytest.raises(ValueError):
      argmin_1d(np.empty(0, dtype=np.float32))


# ---------------------------------------------------------------------------
# 3. CPU float16 / bfloat16 dense & batched GEMM via BLAS
# ---------------------------------------------------------------------------


def test_issue288_float16_dense_and_batched_matmul_use_cpu_blas():
  """CPU ``float16`` dense, transposed, batched, and matvec products dispatch to BLAS ``@gemm``."""

  @par.jit
  def matmul_fn(a, b):
    return a @ b

  @par.jit
  def matmul_at_b(a, b):
    return a.T @ b

  @par.jit
  def matmul_a_bt(a, b):
    return a @ b.T

  rng = np.random.default_rng(152)
  # Dyadic half values ensure exact FP32 accumulation across reduction orders.
  a = rng.integers(-16, 17, size=(128, 96)).astype(np.float16) / np.float16(32)
  b = rng.integers(-16, 17, size=(96, 64)).astype(np.float16) / np.float16(32)
  expected = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float16)

  ba = rng.integers(-8, 9, size=(4, 32, 48)).astype(np.float16) / np.float16(16)
  bb = rng.integers(-8, 9, size=(4, 48, 24)).astype(np.float16) / np.float16(16)
  expected_b = (ba.astype(np.float64) @ bb.astype(np.float64)).astype(np.float16)

  bb_2d = rng.integers(-8, 9, size=(48, 24)).astype(np.float16) / np.float16(16)
  expected_bcast = (ba.astype(np.float64) @ bb_2d.astype(np.float64)).astype(np.float16)

  v = rng.integers(-8, 9, size=(96,)).astype(np.float16) / np.float16(16)
  expected_mv = (a.astype(np.float64) @ v.astype(np.float64)).astype(np.float16)

  a_t_src = rng.integers(-8, 9, size=(96, 128)).astype(np.float16) / np.float16(16)
  b_t_src = rng.integers(-8, 9, size=(64, 96)).astype(np.float16) / np.float16(16)

  from parakeet.backends import blas as _blas

  with par.options(backend="multicore", num_threads=4, verify=True, blas=True):
    spec_dense = matmul_fn.specialize(a, b)
    out_dense = matmul_fn(a, b)
    np.testing.assert_array_equal(out_dense, expected)

    spec_batch = matmul_fn.specialize(ba, bb)
    out_batch = matmul_fn(ba, bb)
    np.testing.assert_array_equal(out_batch, expected_b)

    out_bcast = matmul_fn(ba, bb_2d)
    np.testing.assert_array_equal(out_bcast, expected_bcast)

    out_mv = matmul_fn(a, v)
    np.testing.assert_array_equal(out_mv, expected_mv)

    out_at_b = matmul_at_b(a_t_src, b)
    np.testing.assert_array_equal(out_at_b, (a_t_src.T.astype(np.float64) @ b.astype(np.float64)).astype(np.float16))

    out_a_bt = matmul_a_bt(a, b_t_src)
    np.testing.assert_array_equal(out_a_bt, (a.astype(np.float64) @ b_t_src.T.astype(np.float64)).astype(np.float16))

    # Mixed precision float16 @ float32
    b_f32 = b.astype(np.float32)
    out_mixed = matmul_fn(a, b_f32)
    np.testing.assert_allclose(out_mixed, a.astype(np.float32) @ b_f32, rtol=1e-5, atol=1e-5)

    # Zero-sized edge cases
    z0 = np.empty((0, 16), dtype=np.float16)
    z1 = np.empty((16, 8), dtype=np.float16)
    assert matmul_fn(z0, z1).shape == (0, 8)
    z2 = np.ones((8, 0), dtype=np.float16)
    z3 = np.ones((0, 6), dtype=np.float16)
    np.testing.assert_array_equal(matmul_fn(z2, z3), np.zeros((8, 6), dtype=np.float16))

    if _blas.available():
      assert _has_rtcall(spec_dense.function, "gemm"), f"Expected @gemm for float16 dense matmul:\n{spec_dense.ir}"
      assert _has_rtcall(spec_batch.function, "gemm"), f"Expected @gemm for float16 batched matmul:\n{spec_batch.ir}"

  # Verify blas=False fallback still works accurately
  with par.options(backend="multicore", num_threads=2, verify=True, blas=False):
    out_noblas = matmul_fn(a, b)
    np.testing.assert_array_equal(out_noblas, expected)


# ---------------------------------------------------------------------------
# 4. CUDA RNA-seq transcript quantification & schedule upper-bound propagation
# ---------------------------------------------------------------------------


def test_issue288_schedule_dominating_upper_bound_from_if_check():
  """``schedule_ops`` proves ``n <= C`` after ``if (n > 0): check (n <= C)`` and keeps tiny ops serial."""
  from parakeet.ndtypes import BufType, Float64
  from parakeet.syntax import ops
  from parakeet.target import TargetProfile

  n_var = ir.Var("n", ops.I)
  x_buf = ir.Var("x", BufType(Float64))
  x_off, x_n0 = ir.Var("x_off", ops.I), ir.Var("x_n0", ops.I)
  iv = ir.Var("i", ops.I)
  acc_a, acc_b, res = ir.Var("a", Float64), ir.Var("b", Float64), ir.Var("r", Float64)
  fsc = ir.Scope("function")
  rsc = ir.Scope("reduce", fsc)
  red = ir.IndexReduce(
    (n_var,),
    (iv,),
    [],
    [
      ir.Fold(
        res,
        ir.Load(x_buf, iv),
        acc_a,
        acc_b,
        [],
        ops.prim("add", (acc_a, acc_b), Float64),
        ir.Const(0.0, Float64),
        "add",
      )
    ],
    rsc,
    fsc,
    parallel=True,
  )
  guard = ir.If(
    ops.cmp("gt", n_var, ops.ZERO),
    [ir.Check(ops.cmp("le", n_var, ir.Const(8, ops.I)), ir.ErrorInfo("IndexError", "oob", None), ())],
    [],
  )
  fn = ir.Function(
    "tiny_bounded",
    [n_var, ir.ArrayParam(x_buf, x_off, (x_n0,), None)],
    [guard, red],
    [res],
    fsc,
  )

  gpu_target = TargetProfile.cuda_default() if hasattr(TargetProfile, "cuda_default") else TargetProfile(kind="cuda")
  schedule.schedule_ops(fn, target=gpu_target)
  assert red.schedule is not None
  assert not red.schedule.is_parallel
  assert red.schedule.reason == "tiny"


def test_issue288_rnaseq_em_no_cuda_kernels_inside_eq_loop(monkeypatch):
  """``rnaseq_quant_kmer_em_rolling`` must not launch CUDA kernels inside the inner EM ``for c in range(n_eq)`` loop."""
  import sys

  from examples.bio_extended import build_kmer_tx_index, make_rnaseq_dataset, rnaseq_quant_kmer_em_rolling

  tx, sr, truth = make_rnaseq_dataset(n_genes=10, isoforms_per_gene=3, n_reads=1000, read_len=100, seed=7)
  kidx = build_kmer_tx_index(tx, k=21)
  quant_args = tuple(kidx[key] for key in ("ht", "post_offs", "post_tx", "eff_lens", "n_tx"))

  # Verify CPU numerical accuracy
  with par.options(backend="multicore", num_threads=4, verify=True):
    est = rnaseq_quant_kmer_em_rolling(sr, *quant_args, _backend="multicore")
  r = float(np.corrcoef(est, truth)[0, 1])
  assert r >= 0.95, f"RNA-seq EM correlation too low: r={r:.4f}"

  if sys.platform == "win32":
    return

  from parakeet.backends.cuda import CudaDevice

  monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
  par.api._backends.pop("cuda", None)
  CudaDevice._instance = None
  try:
    # Verify simulated CUDA IR has zero ParLoops inside any doubly-nested sequential ForRange (the EM eq-class loop)
    with par.options(backend="cuda", verify=True):
      spec = rnaseq_quant_kmer_em_rolling.specialize(sr, *quant_args, _backend="cuda")
  finally:
    par.api._backends.pop("cuda", None)
    CudaDevice._instance = None

  def _find_parloops_in_nested_for(stmts: list[ir.Stmt], for_depth: int = 0) -> list[ir.ParLoop]:
    found: list[ir.ParLoop] = []
    for st in stmts:
      if isinstance(st, ir.ParLoop):
        if for_depth >= 2:
          found.append(st)
      elif isinstance(st, ir.ForRange):
        found.extend(_find_parloops_in_nested_for(st.body, for_depth + 1))
      else:
        for sub in ir.sub_blocks(st):
          found.extend(_find_parloops_in_nested_for(sub, for_depth))
    return found

  bad_parloops = _find_parloops_in_nested_for(spec.function.body)
  assert not bad_parloops, (
    f"Found {len(bad_parloops)} CUDA ParLoop(s) inside nested sequential EM ForRange loop:\n{spec.ir}"
  )
  kernels = getattr(spec.module, "kernels", [])
  assert len(kernels) <= 12, f"Expected <= 12 CUDA kernels for rnaseq_quant_kmer_em_rolling, got {len(kernels)}"


def test_issue288_schedule_upper_bound_soundness_edge_cases():
  """Adversarial soundness tests for dominating upper bounds in ``schedule_ops``:
  1. Mutating ``v`` inside ``if (v > 0): check(v <= 8); v = big`` must not leak ``v <= 8`` after the ``if``.
  2. Following ``facts.defs[m] -> x`` must not apply flow-sensitive ``upper[x]`` when ``x`` is mutable.
  3. Unsigned subtraction ``uint32(x) - 10`` must not produce a negative/tiny upper bound on wraparound.
  """
  from parakeet.ndtypes import BufType, Float64, UInt32
  from parakeet.syntax import ops
  from parakeet.target import TargetProfile

  gpu_target = TargetProfile.cuda_default() if hasattr(TargetProfile, "cuda_default") else TargetProfile(kind="cuda")

  def _make_reduce(n_expr, x_buf, fsc):
    iv = ir.Var("i", ops.I)
    acc_a, acc_b, res = ir.Var("a", Float64), ir.Var("b", Float64), ir.Var("r", Float64)
    rsc = ir.Scope("reduce", fsc)
    red = ir.IndexReduce(
      (n_expr,),
      (iv,),
      [],
      [
        ir.Fold(
          res,
          ir.Load(x_buf, iv),
          acc_a,
          acc_b,
          [],
          ops.prim("add", (acc_a, acc_b), Float64),
          ir.Const(0.0, Float64),
          "add",
        )
      ],
      rsc,
      fsc,
      parallel=True,
    )
    return red, res

  # Case 1: v mutated inside s.then after check(v <= 8)
  fsc1 = ir.Scope("function")
  v1 = ir.Var("v", ops.I)
  big1 = ir.Var("big", ops.I)
  x1 = ir.Var("x", BufType(Float64))
  red1, res1 = _make_reduce(v1, x1, fsc1)
  guard1 = ir.If(
    ops.cmp("gt", v1, ops.ZERO),
    [
      ir.Check(ops.cmp("le", v1, ir.Const(8, ops.I)), ir.ErrorInfo("IndexError", "oob", None), ()),
      ir.Assign(v1, big1),
    ],
    [],
  )
  fn1 = ir.Function(
    "mutated_after_check",
    [v1, big1, ir.ArrayParam(x1, ir.Var("xo", ops.I), (ir.Var("xn", ops.I),), None)],
    [guard1, red1],
    [res1],
    fsc1,
  )
  schedule.schedule_ops(fn1, target=gpu_target)
  assert red1.schedule is not None and red1.schedule.is_parallel

  # Case 2: m = x (single def), then x = 4 (x is mutable), then if x < 64: reduce(m)
  fsc2 = ir.Scope("function")
  big2 = ir.Var("big", ops.I)
  x2 = ir.Var("x", ops.I)
  m2 = ir.Var("m", ops.I)
  arr2 = ir.Var("arr", BufType(Float64))
  red2, res2 = _make_reduce(m2, arr2, fsc2)
  body2 = [
    ir.Assign(x2, big2),
    ir.Assign(m2, x2),
    ir.Assign(x2, ir.Const(4, ops.I)),
    ir.If(ops.cmp("lt", x2, ir.Const(64, ops.I)), [red2], []),
  ]
  fn2 = ir.Function(
    "mutable_def_chain",
    [big2, ir.ArrayParam(arr2, ir.Var("ao", ops.I), (ir.Var("an", ops.I),), None)],
    body2,
    [res2],
    fsc2,
  )
  schedule.schedule_ops(fn2, target=gpu_target)
  assert red2.schedule is not None and red2.schedule.is_parallel

  # Case 3: unsigned subtraction wraparound uint32(u) - 10 cast to int64
  fsc3 = ir.Scope("function")
  u3 = ir.Var("u", UInt32)
  diff3 = ir.Var("diff", UInt32)
  n3 = ir.Var("n", ops.I)
  arr3 = ir.Var("arr", BufType(Float64))
  red3, res3 = _make_reduce(n3, arr3, fsc3)
  body3 = [
    ir.If(
      ops.cmp("le", u3, ir.Const(5, UInt32)),
      [
        ir.Assign(diff3, ops.prim("sub", (u3, ir.Const(10, UInt32)), UInt32)),
        ir.Assign(n3, ir.Cast(diff3, ops.I)),
        red3,
      ],
      [],
    ),
  ]
  fn3 = ir.Function(
    "unsigned_sub_wrap",
    [u3, ir.ArrayParam(arr3, ir.Var("bo", ops.I), (ir.Var("bn", ops.I),), None)],
    body3,
    [res3],
    fsc3,
  )
  schedule.schedule_ops(fn3, target=gpu_target)
  assert red3.schedule is not None and red3.schedule.is_parallel

  # Case 4: reversed assignment order `x = 4; x = big; m = x` must not leak Const(4) via facts.defs
  fsc4 = ir.Scope("function")
  big4 = ir.Var("big", ops.I)
  x4 = ir.Var("x", ops.I)
  m4 = ir.Var("m", ops.I)
  arr4 = ir.Var("arr", BufType(Float64))
  red4, res4 = _make_reduce(m4, arr4, fsc4)
  fn4 = ir.Function(
    "mutable_const_first",
    [big4, ir.ArrayParam(arr4, ir.Var("co", ops.I), (ir.Var("cn", ops.I),), None)],
    [ir.Assign(x4, ir.Const(4, ops.I)), ir.Assign(x4, big4), ir.Assign(m4, x4), red4],
    [res4],
    fsc4,
  )
  schedule.schedule_ops(fn4, target=gpu_target)
  assert red4.schedule is not None and red4.schedule.is_parallel

  # Case 5: _entry_has_cpu_loops must NOT skip an unrelated large ForRange in orelse
  from parakeet.backends.c import _entry_has_cpu_loops

  flag = ir.Var("flag", ops.I)
  iv5 = ir.Var("i5", ops.I)
  p_loop = ir.ParLoop(
    ir.Const(16, ops.I),
    ir.Const(4, ops.I),
    ir.Var("ch", ops.I),
    ir.Var("st", ops.I),
    ir.Var("sp", ops.I),
    [],
    ir.Scope("par"),
  )
  unrelated_if = ir.If(
    ops.cmp("ge", flag, ir.Const(1, ops.I)),
    [p_loop],
    [ir.ForRange(iv5, ir.Const(0, ops.I), ir.Const(10_000_000, ops.I), ir.Const(1, ops.I), [], ir.Scope("for"))],
  )
  assert _entry_has_cpu_loops([unrelated_if], {}) is True
