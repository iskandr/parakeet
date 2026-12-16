"""Regression tests verifying algebraic graph, fusion, schedule, and scatter promotion
rely on general IR law proofs rather than hardcoded op-name allowlists."""

from __future__ import annotations

import numpy as np

import parakeet as par
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms.algebraic_graph import _analyze_fold_law, _is_comm_assoc_fold
from parakeet.transforms.analysis import BufferInfo, IndexFacts
from parakeet.transforms.fusion import compatible
from parakeet.transforms.normalize import promote_bijective_scatter
from parakeet.transforms.schedule import schedule_ops


def _make_custom_add_fold(val: ir.Expr, *, init: ir.Expr | None = None, op: str | None = None) -> ir.Fold:
  a = ir.Var("a", Float32)
  b = ir.Var("b", Float32)
  res = ir.Var("res", Float32)
  return ir.Fold(
    result=res,
    value=val,
    a=a,
    b=b,
    combine=[],
    combined=ops.prim("add", (a, b), Float32),
    init=init,
    op=op,
  )


def _make_monoid_ab_fold(val: ir.Expr, *, init: ir.Expr | None = None) -> ir.Fold:
  """Custom associative+commutative monoid ``a + b + a * b`` (identity 0, ``op=None``)."""
  a = ir.Var("a", Float32)
  b = ir.Var("b", Float32)
  res = ir.Var("res", Float32)
  comb = ops.prim("add", (ops.prim("add", (a, b), Float32), ops.prim("mul", (a, b), Float32)), Float32)
  return ir.Fold(result=res, value=val, a=a, b=b, combine=[], combined=comb, init=init, op=None)


def _make_nonassoc_sub_fold(val: ir.Expr, *, init: ir.Expr | None = None) -> ir.Fold:
  a = ir.Var("a", Float32)
  b = ir.Var("b", Float32)
  res = ir.Var("res", Float32)
  return ir.Fold(
    result=res,
    value=val,
    a=a,
    b=b,
    combine=[],
    combined=ops.prim("sub", (a, b), Float32),
    init=init,
    op=None,
  )


def test_algebraic_graph_accepts_unnamed_comm_assoc_folds():
  """Algebraic graph marginal check must accept op=None folds proven associative+commutative."""
  src = ir.Var("src", BufType(Float32))
  idx = ir.Var("i", Int64)
  v = ir.Load(src, idx)

  for f in (
    _make_custom_add_fold(v, op="add"),
    _make_custom_add_fold(v, op=None),
    _make_monoid_ab_fold(v),
  ):
    law = _analyze_fold_law(f)
    assert _is_comm_assoc_fold(f, law), f"expected comm+assoc match for fold op={f.op}"

  f_sub = _make_nonassoc_sub_fold(v)
  assert not _is_comm_assoc_fold(f_sub, _analyze_fold_law(f_sub))


def test_sibling_reduction_fusion_uses_law_analysis_not_op_tag():
  """Sibling fusion must treat custom associative folds identically to tagged ops,
  and still refuse merging associative with non-associative folds."""
  src = ir.Var("src", BufType(Float32))
  n = ir.Const(64, Int64)
  i1, i2, i3 = ir.Var("i1", Int64), ir.Var("i2", Int64), ir.Var("i3", Int64)
  z = ir.Const(0.0, Float32)

  sc = ir.Scope("fn")
  r_builtin = ir.IndexReduce(
    (n,), (i1,), [], [_make_custom_add_fold(ir.Load(src, i1), init=z, op="add")], ir.Scope("r", sc), sc, parallel=True
  )
  r_custom_assoc = ir.IndexReduce(
    (n,), (i2,), [], [_make_monoid_ab_fold(ir.Load(src, i2), init=z)], ir.Scope("r", sc), sc, parallel=True
  )
  r_nonassoc = ir.IndexReduce(
    (n,), (i3,), [], [_make_nonassoc_sub_fold(ir.Load(src, i3), init=z)], ir.Scope("r", sc), sc, parallel=True
  )

  facts = IndexFacts()
  assert compatible(r_builtin, r_custom_assoc, facts)
  assert not compatible(r_builtin, r_nonassoc, facts)


def test_schedule_marks_custom_associative_reduce_parallel():
  """Scheduler must prove parallelism of op=None associative reductions via law analysis."""
  src = ir.Var("src", BufType(Float32))
  n = ir.Const(4096, Int64)
  i = ir.Var("i", Int64)
  sc = ir.Scope("fn")
  red = ir.IndexReduce(
    (n,),
    (i,),
    [],
    [_make_monoid_ab_fold(ir.Load(src, i), init=ir.Const(0.0, Float32))],
    ir.Scope("r", sc),
    sc,
    parallel=True,
  )
  fn = ir.Function(
    name="custom_monoid_reduce",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (ir.Var("n", Int64),), None)],
    body=[red],
    results=[red.folds[0].result],
    scope=sc,
  )
  schedule_ops(fn)
  assert red.schedule is not None
  assert red.schedule.reason != "non_associative"


def _build_transpose_scatter(op: str, *, fold: ir.Fold | None = None, fresh_zero: bool = True):
  """Build a 2-D transpose scatter ``(M, N) -> (N, M)`` via flat mixed-radix divmod."""
  sc = ir.Scope("fn")
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  m, n = ir.Const(8, Int64), ir.Const(12, Int64)
  mn = ir.Const(96, Int64)
  i0 = ir.Var("i0", Int64)
  i1 = ir.Var("i1", Int64)
  flat = ops.prim("add", (ops.prim("mul", (i0, n), Int64), i1), Int64)
  q = ir.Var("q", Int64)
  r = ir.Var("r", Int64)
  body = [
    ir.Assign(q, ops.prim("floordiv", (flat, n), Int64)),
    ir.Assign(r, ops.prim("sub", (flat, ops.prim("mul", (q, n), Int64)), Int64)),
  ]
  target = ops.prim("add", (ops.prim("mul", (r, m), Int64), q), Int64)
  u = ir.ScatterUpdate(dst, ir.Load(src, flat), op, fold=fold)
  sct = ir.IndexScatter((m, n), (i0, i1), body, mn, target, [u], ir.Scope("sc", sc), parallel=True)
  alloc = ir.Alloc(dst, mn, zero=fresh_zero)
  fn_body = [alloc, sct]
  fn = ir.Function(
    name="t_sct",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (ir.Var("m", Int64), ir.Var("n", Int64)), None)],
    body=fn_body,
    results=[dst],
    scope=sc,
  )
  binfo = BufferInfo.analyze(fn)
  return sct, fn_body, binfo, ({dst.uid} if fresh_zero else set()), dst


def test_injective_transpose_scatter_promotes_for_builtin_max_and_custom_folds():
  """Transpose scatter promotion must fire for built-in add, built-in max, explicit Fold(a+b),
  and custom associative monoid Fold(a+b+a*b), never loading a fresh zero destination while
  preserving exact IEEE-754 float behavior (#484) and eliding combiners when bit-exact."""
  # 1. Built-in add on fresh zero -> promotes with zero Load(dst)
  sct_add, _, binfo_add, z_add, dst_add = _build_transpose_scatter("add", fresh_zero=True)
  m_add = promote_bijective_scatter(sct_add, IndexFacts(), binfo_add, z_add)
  assert isinstance(m_add, ir.IndexMap)
  assert not any(
    isinstance(x, ir.Load) and x.buf.uid == dst_add.uid
    for st in m_add.body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )

  # 2. Built-in max on non-fresh dst -> promotes to lock-free IndexMap and MUST keep Load(dst)
  sct_max, _, binfo_max, _, dst_max = _build_transpose_scatter("max", fresh_zero=False)
  m_max = promote_bijective_scatter(sct_max, IndexFacts(), binfo_max, set())
  assert isinstance(m_max, ir.IndexMap)
  assert any(
    isinstance(x, ir.Load) and x.buf.uid == dst_max.uid
    for st in m_max.body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )
  # Built-in max on fresh zero -> substitutes Const(0.0) without Load(dst), keeping max(0.0, val)
  sct_max_z, _, binfo_max_z, z_max, dst_max_z = _build_transpose_scatter("max", fresh_zero=True)
  m_max_z = promote_bijective_scatter(sct_max_z, IndexFacts(), binfo_max_z, z_max)
  assert isinstance(m_max_z, ir.IndexMap)
  assert not any(
    isinstance(x, ir.Load) and x.buf.uid == dst_max_z.uid
    for st in m_max_z.body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )
  assert any(
    isinstance(x, ir.Prim) and x.op == "max" for st in m_max_z.body for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)
  )

  # 3. Explicit op=None Fold(a + b) on fresh zero -> promotes with zero Load(dst)
  dummy_val = ir.Const(0.0, Float32)
  f_add = _make_custom_add_fold(dummy_val, op=None)
  sct_fadd, _, binfo_fa, z_fa, dst_fa = _build_transpose_scatter("fold", fold=f_add, fresh_zero=True)
  m_fa = promote_bijective_scatter(sct_fadd, IndexFacts(), binfo_fa, z_fa)
  assert isinstance(m_fa, ir.IndexMap)
  assert not any(
    isinstance(x, ir.Load) and x.buf.uid == dst_fa.uid
    for st in m_fa.body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )

  # 4. Float32 custom monoid Fold(a + b + a*b) on fresh zero (#484): promotes with zero Load(dst),
  #    AND retains combiner over Const(0.0) so 0*inf == NaN and 0.0 + (-0.0) == +0.0 stay bit-exact!
  f_ab = _make_monoid_ab_fold(dummy_val)
  sct_ab, _, binfo_ab, z_ab, dst_ab = _build_transpose_scatter("fold", fold=f_ab, fresh_zero=True)
  m_ab = promote_bijective_scatter(sct_ab, IndexFacts(), binfo_ab, z_ab)
  assert isinstance(m_ab, ir.IndexMap)
  assert not any(
    isinstance(x, ir.Load) and x.buf.uid == dst_ab.uid
    for st in m_ab.body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )
  assert any(
    isinstance(x, ir.Prim) and x.op == "mul" for st in m_ab.body for e in ir.stmt_exprs(st) for x in ir.walk_expr(e)
  )


def test_injective_float32_custom_fold_preserves_ieee_inf_nan_and_signbit_484():
  """Differential native CPU test for #484: promoted float32 custom fold (a + b) + a * b on
  fresh zero destination must match unpromoted scatter bit-for-bit on +inf, -inf, -0.0, +0.0,
  NaN, and finite values."""
  import ctypes

  from parakeet.backends.c import CModule
  from parakeet.transforms.lowering import lower
  from parakeet.transforms.verify import verify

  def _run_ir(inp: np.ndarray, *, promote: bool) -> np.ndarray:
    sc = ir.Scope("fn")
    src = ir.Var("src", BufType(Float32))
    dst = ir.Var("dst", BufType(Float32))
    i_v = ir.Var("i", Int64)
    n_v = ir.Var("n", Int64)
    a, b = ir.Var("a", Float32), ir.Var("b", Float32)
    comb = ops.prim("add", (ops.prim("add", (a, b), Float32), ops.prim("mul", (a, b), Float32)), Float32)
    fold = ir.Fold(ir.Var("r", Float32), ir.Load(src, i_v), a, b, [], comb, ir.Const(0.0, Float32), op=None)
    sct = ir.IndexScatter(
      (n_v,),
      (i_v,),
      [],
      n_v,
      i_v,
      [ir.ScatterUpdate(dst, ir.Load(src, i_v), "fold", fold=fold, associative=True, commutative=True)],
      ir.Scope("sc", sc),
      parallel=False,
    )
    fn = ir.Function(
      name="f_484_prom" if promote else "f_484_orig",
      params=[ir.ArrayParam(src, ir.Var("off", Int64), (n_v,), None, writes=False)],
      results=[ir.ArrayResult(dst, ops.ZERO, (n_v,), (ops.ONE,), Float32)],
      body=[ir.Alloc(dst, n_v, zero=True), sct, ir.ReleaseScope(sc)],
      scope=sc,
    )
    verify(fn, "before")
    if promote:
      m = promote_bijective_scatter(sct, IndexFacts.from_function(fn), BufferInfo.analyze(fn), {dst.uid})
      assert isinstance(m, ir.IndexMap)
      fn.body[1] = m
      verify(fn, "after")
    lower(fn)
    mod = CModule(fn)
    from parakeet.api import _decode_array_leaf, get_backend

    hdr = get_backend("c").header()
    ia = (ctypes.c_int64 * mod.n_ia)(*hdr, inp.ctypes.data, inp.nbytes, 0, len(inp))
    fa = (ctypes.c_double * max(mod.n_fa, 1))(0.0)
    io = (ctypes.c_int64 * mod.n_io)(0)
    fo = (ctypes.c_double * max(mod.n_fo, 1))(0.0)
    err = (ctypes.c_int64 * 8)(0)
    rc = mod.entry(ia, fa, io, fo, err)
    assert rc == 0
    _, _, _, o_pos = mod.results_plan[0]
    dt = np.dtype(np.float32)
    return _decode_array_leaf(
      dt,
      dt.str,
      dt.itemsize,
      (int(io[o_pos + 4]),),
      (int(io[o_pos + 5]) * dt.itemsize,),
      int(io[o_pos]),
      int(io[o_pos + 1]),
      int(io[o_pos + 2]),
      int(io[o_pos + 3]),
      [inp],
      None,
      None,
      mod.decref,
    )

  inp = np.array([np.inf, -np.inf, -0.0, 0.0, np.nan, 1.25], dtype=np.float32)
  out_orig = _run_ir(inp, promote=False)
  out_prom = _run_ir(inp, promote=True)
  assert np.isnan(out_orig[0]) and np.isnan(out_prom[0])
  assert np.isnan(out_orig[1]) and np.isnan(out_prom[1])
  assert out_orig[2] == 0.0 and out_prom[2] == 0.0
  assert bool(np.signbit(out_orig[2])) is bool(np.signbit(out_prom[2]))
  assert bool(np.signbit(out_orig[3])) is bool(np.signbit(out_prom[3]))
  assert np.isnan(out_orig[4]) and np.isnan(out_prom[4])
  assert out_orig[5] == np.float32(1.25) and out_prom[5] == np.float32(1.25)


def test_injective_hole_leaving_two_field_order_sensitive_scatter_and_colliding_control():
  """Acceptance test: two-field, non-associative, order-sensitive user update with non-zero
  initial state and hole-leaving injective map promotes to lock-free IndexMap, while a
  colliding map stays IndexScatter to preserve sequential update order."""
  sc = ir.Scope("fn")
  src0 = ir.Var("src0", BufType(Float32))
  src1 = ir.Var("src1", BufType(Float32))
  dst0 = ir.Var("dst0", BufType(Float32))
  dst1 = ir.Var("dst1", BufType(Float32))
  i = ir.Var("i", Int64)

  # Two-field order-sensitive combiner: (a0, a1) <- (a0 * 2 + b0, a1 - a0 + b1)
  a0, b0 = ir.Var("a0", Float32), ir.Var("b0", Float32)
  a1, b1 = ir.Var("a1", Float32), ir.Var("b1", Float32)
  c0 = ops.prim("add", (ops.prim("mul", (a0, ir.Const(2.0, Float32)), Float32), b0), Float32)
  c1 = ops.prim("add", (ops.prim("sub", (a1, a0), Float32), b1), Float32)
  carry = ir.Carry(result=ir.Var("r1", Float32), value=ir.Load(src1, i), a=a1, b=b1, combined=c1, init=None)
  fold = ir.Fold(
    result=ir.Var("r0", Float32), value=ir.Load(src0, i), a=a0, b=b0, combine=[], combined=c0, carries=[carry], op=None
  )
  u0 = ir.ScatterUpdate(dst0, ir.Load(src0, i), "fold", fold=fold, associative=False, commutative=False)
  u1 = ir.ScatterUpdate(dst1, ir.Load(src1, i), "fold_carry", associative=False, commutative=False)

  # Injective hole-leaving target: i * 2 + 1 into dest_size = 16
  tgt_inj = ops.prim("add", (ops.prim("mul", (i, ir.Const(2, Int64)), Int64), ir.Const(1, Int64)), Int64)
  sct_inj = ir.IndexScatter(
    (ir.Const(6, Int64),), (i,), [], ir.Const(16, Int64), tgt_inj, [u0, u1], ir.Scope("sc", sc), parallel=False
  )
  m_inj = promote_bijective_scatter(sct_inj, IndexFacts(), None, set())
  assert isinstance(m_inj, ir.IndexMap)
  # Must load BOTH old fields (non-zero initial state, non-identity combiner!)
  loaded_bufs = {
    x.buf.uid for st in m_inj.body for e in ir.stmt_exprs(st) for x in ir.walk_expr(e) if isinstance(x, ir.Load)
  }
  assert dst0.uid in loaded_bufs and dst1.uid in loaded_bufs

  # Colliding target: i % 4 -> MUST NOT promote!
  tgt_col = ops.prim("mod", (i, ir.Const(4, Int64)), Int64)
  sct_col = ir.IndexScatter(
    (ir.Const(12, Int64),), (i,), [], ir.Const(4, Int64), tgt_col, [u0, u1], ir.Scope("sc", sc), parallel=False
  )
  m_col = promote_bijective_scatter(sct_col, IndexFacts(), None, set())
  assert m_col is None


def test_end_to_end_injective_and_colliding_two_field_order_sensitive_scatter():
  """End-to-end compiled execution of a two-field order-sensitive user scatter update with
  non-zero initial state: verifies exact results for both an injective hole-leaving map
  and a colliding map."""

  def combine(acc, item):
    a0, a1 = acc
    b0, b1 = item
    return (a0 * np.float32(2.0) + b0, a1 - a0 + b1)

  @par.jit
  def run_scatter_inj(vals0, vals1):
    idx = np.arange(vals0.shape[0], dtype=np.int64) * 2 + 1
    return par.scatter_reduce(16, idx, (vals0, vals1), combine, init=(np.float32(3.5), np.float32(10.0)))

  @par.jit
  def run_scatter_col(vals0, vals1, idx):
    return par.scatter_reduce(16, idx, (vals0, vals1), combine, init=(np.float32(3.5), np.float32(10.0)))

  vals0 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
  vals1 = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float32)

  # 1. Injective hole-leaving map: i * 2 + 1 (verifies promotion to lock-free IndexMap + holes untouched!)
  out0, out1 = run_scatter_inj(vals0, vals1)
  ref0 = np.full(16, 3.5, dtype=np.float32)
  ref1 = np.full(16, 10.0, dtype=np.float32)
  for k in range(len(vals0)):
    t = k * 2 + 1
    ref0[t], ref1[t] = combine((ref0[t], ref1[t]), (vals0[k], vals1[k]))
  np.testing.assert_allclose(out0, ref0, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(out1, ref1, rtol=1e-6, atol=1e-6)

  # 2. Colliding map: repeats indices in non-trivial order to catch any reordering
  idx_col = np.array([2, 0, 2, 1, 0, 2], dtype=np.int64)
  out0_c, out1_c = run_scatter_col(vals0, vals1, idx_col)
  ref0_c = np.full(16, 3.5, dtype=np.float32)
  ref1_c = np.full(16, 10.0, dtype=np.float32)
  for k in range(len(idx_col)):
    t = int(idx_col[k])
    ref0_c[t], ref1_c[t] = combine((ref0_c[t], ref1_c[t]), (vals0[k], vals1[k]))
  np.testing.assert_allclose(out0_c, ref0_c, rtol=1e-6, atol=1e-6)
  np.testing.assert_allclose(out1_c, ref1_c, rtol=1e-6, atol=1e-6)
