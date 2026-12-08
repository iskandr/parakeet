"""Unit tests for shared Value-Level SSA analyses and expanding-map rematerialization."""

from __future__ import annotations

from parakeet.ndtypes import Bool, Float32, Int64
from parakeet.ssa import (
  Check,
  Const,
  Expand,
  ForRange,
  Function,
  If,
  LiteralTensor,
  LoopCarry,
  Map,
  Phi,
  Recur,
  RecurInitRegion,
  Reduce,
  Scatter,
  ScatterUpdate,
  TensorGet,
  TensorType,
  Val,
  clone_ssa_block,
  collect_external_tensor_reads,
  collect_ssa_defs,
  count_ssa_uses,
  is_expanding_map,
  ssa_algebraic_simplify,
  ssa_expr_cost,
  ssa_map_cost,
  ssa_map_is_pure,
  ssa_rematerialize_expanding_maps,
  verify_ssa,
)
from parakeet.syntax import ir, ops


def _simple_add_fold(val: ir.Expr, dtype=Float32) -> ir.Fold:
  a = ir.Var("fa", dtype)
  b = ir.Var("fb", dtype)
  r = ir.Var("fr", dtype)
  return ir.Fold(r, val, a, b, [], ops.prim("add", (a, b), dtype), ir.Const(0.0, dtype), op="add")


def test_count_ssa_uses_and_collect_ssa_defs():
  m_dim = ir.Var("M", Int64)
  x = Val("x", TensorType(Float32, (m_dim,)))
  i = ir.Var("i", Int64)
  y = Val("y", TensorType(Float32, (m_dim,)))
  m = Map(
    shape=(m_dim,),
    indices=(i,),
    body=[],
    results=(y,),
    yields=(ops.prim("add", (TensorGet(x, (i,)), TensorGet(x, (i,))), Float32),),
  )
  j = ir.Var("j", Int64)
  s_val = Val("s", Float32)
  red = Reduce(
    shape=(m_dim,),
    indices=(j,),
    folds=(_simple_add_fold(TensorGet(y, (j,))),),
    body=[],
    results=(s_val,),
  )
  fn = Function("f", [m_dim, x], [m, red], [s_val])
  verify_ssa(fn, "test_use_def")

  uses = count_ssa_uses(fn)
  defs = collect_ssa_defs(fn)
  assert uses[x.uid] == 2
  assert uses[y.uid] == 1
  assert uses[s_val.uid] == 1
  assert defs[y.uid] is m
  assert defs[s_val.uid] is red
  assert collect_external_tensor_reads(m) == [x]
  assert collect_external_tensor_reads(red) == [y]


def test_ssa_purity_and_cost_estimation():
  m_dim = ir.Var("M", Int64)
  x = Val("x", TensorType(Float32, (m_dim,)))
  i = ir.Var("i", Int64)
  y_cheap = Val("y_cheap", TensorType(Float32, (m_dim,)))
  m_cheap = Map(
    shape=(m_dim,),
    indices=(i,),
    body=[],
    results=(y_cheap,),
    yields=(ops.prim("add", (TensorGet(x, (i,)), ir.Const(1.0, Float32)), Float32),),
  )
  assert ssa_map_is_pure(m_cheap)
  assert ssa_expr_cost(m_cheap.yields[0]) == 3  # TensorGet (2) + add (1)
  assert ssa_map_cost(m_cheap) == 3

  y_exp = Val("y_exp", TensorType(Float32, (m_dim,)))
  m_exp = Map(
    shape=(m_dim,),
    indices=(ir.Var("i2", Int64),),
    body=[],
    results=(y_exp,),
    yields=(ops.prim("exp", (TensorGet(x, (ir.Var("i2", Int64),)),), Float32),),
  )
  assert ssa_map_is_pure(m_exp)
  assert ssa_map_cost(m_exp) > 8

  # Ordered maps and maps containing Check are impure
  m_ord = Map(shape=(m_dim,), indices=(i,), body=[], results=(y_cheap,), yields=(ir.Const(0.0, Float32),), ordered=True)
  assert not ssa_map_is_pure(m_ord)
  m_chk = Map(
    shape=(m_dim,),
    indices=(i,),
    body=[Check(ops.cmp("gt", m_dim, ops.ZERO), ir.ErrorInfo("ValueError", "bad"))],
    results=(y_cheap,),
    yields=(ir.Const(0.0, Float32),),
  )
  assert not ssa_map_is_pure(m_chk)


def test_is_expanding_map_symbolic_and_sampled():
  m_dim = ir.Var("M", Int64)
  n_dim = ir.Var("N", Int64)
  d_dim = ir.Var("D", Int64)
  x = Val("x", TensorType(Float32, (m_dim, d_dim)))
  y = Val("y", TensorType(Float32, (n_dim, d_dim)))

  i, j, k = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  dot_v = Val("dot", Float32)
  c_val = Val("c", TensorType(Float32, (m_dim, n_dim)))
  prod = ops.prim("mul", (TensorGet(x, (i, k)), TensorGet(y, (j, k))), Float32)
  red = Reduce(shape=(d_dim,), indices=(k,), folds=(_simple_add_fold(prod),), body=[], results=(dot_v,))
  c_map = Map(shape=(m_dim, n_dim), indices=(i, j), body=[red], results=(c_val,), yields=(dot_v,))

  # Purely symbolic: (M, N) from (M, D) + (N, D) is expanding
  assert is_expanding_map(c_map)
  # Sampled large N vs small D: strictly expanding (1024*1024 > 1024*16 + 1024*16)
  assert is_expanding_map(c_map, dim_samples={m_dim.uid: 1024, n_dim.uid: 1024, d_dim.uid: 16})
  # Sampled tiny M, N vs huge D: NOT expanding (4*4 <= 4*128 + 4*128)
  assert not is_expanding_map(c_map, dim_samples={m_dim.uid: 4, n_dim.uid: 4, d_dim.uid: 128})

  # Same-shape unary elementwise map is NOT expanding
  u_val = Val("u", TensorType(Float32, (m_dim, d_dim)))
  i2, k2 = ir.Var("i2", Int64), ir.Var("k2", Int64)
  u_map = Map(
    shape=(m_dim, d_dim),
    indices=(i2, k2),
    body=[],
    results=(u_val,),
    yields=(ops.prim("neg", (TensorGet(x, (i2, k2)),), Float32),),
  )
  assert not is_expanding_map(u_map)


def test_clone_ssa_block_all_ops_and_control_flow():
  n_dim = ir.Var("N", Int64)
  x = Val("x", TensorType(Float32, (n_dim,)))
  flag = ir.Var("flag", Bool)

  # 1. Map
  i = ir.Var("i", Int64)
  t1 = Val("t1", Float32)
  m_res = Val("m_res", TensorType(Float32, (n_dim,)))
  m_stmt = Map(
    shape=(n_dim,),
    indices=(i,),
    body=[Const(t1, ops.prim("add", (TensorGet(x, (i,)), ir.Const(1.0, Float32)), Float32))],
    results=(m_res,),
    yields=(t1,),
  )
  # 2. Reduce
  j = ir.Var("j", Int64)
  r_res = Val("r_res", Float32)
  r_stmt = Reduce(
    shape=(n_dim,), indices=(j,), folds=(_simple_add_fold(TensorGet(m_res, (j,))),), body=[], results=(r_res,)
  )
  # 3. Recur (1D scan)
  k = ir.Var("k", Int64)
  p_prev = ir.Var("prev", Float32)
  rec_res = Val("rec_res", TensorType(Float32, (n_dim,)))
  rec_stmt = Recur(
    shape=(n_dim,),
    indices=(k,),
    offsets=((-1,),),
    fields=(Float32,),
    init_regions=(RecurInitRegion(values=(ir.Const(0.0, Float32),)),),
    step_body=[],
    results=(rec_res,),
    predecessors=((p_prev,),),
    next_vals=(ops.prim("add", (p_prev, TensorGet(m_res, (k,))), Float32),),
    initial=(ir.Const(0.0, Float32),),
  )
  # 4. Expand (filter)
  e_i = ir.Var("ei", Int64)
  e_tot = Val("e_tot", Int64)
  e_flat = Val("e_flat", TensorType(Int64, (e_tot,)))
  e_stmt = Expand(
    shape=(n_dim,),
    indices=(e_i,),
    count_body=[],
    emit_body=[],
    flat_result=e_flat,
    offsets_result=None,
    total_result=e_tot,
    is_filter=True,
    keep_expr=ops.cmp("gt", TensorGet(m_res, (e_i,)), ir.Const(0.0, Float32)),
  )
  # 5. Scatter
  z_buf = Val("z", TensorType(Float32, (n_dim,)))
  lit_stmt = LiteralTensor(z_buf, zero=True)
  si = ir.Var("si", Int64)
  sc_res = Val("sc_res", TensorType(Float32, (n_dim,)))
  sc_stmt = Scatter(
    shape=(n_dim,),
    indices=(si,),
    updates=(ScatterUpdate(value=TensorGet(m_res, (si,)), op="add"),),
    dests=(si,),
    init_tensor=z_buf,
    result=sc_res,
  )
  # 6. Structured If + ForRange
  phi_res = Val("phi_res", Float32)
  if_stmt = If(
    cond=flag,
    then=[],
    orelse=[],
    phis=(Phi(phi_res, r_res, ir.Const(0.0, Float32)),),
  )
  loop_v = ir.Var("t", Int64)
  acc_iter = Val("acc_it", Float32)
  acc_next = Val("acc_nx", Float32)
  acc_res = Val("acc_out", Float32)
  for_stmt = ForRange(
    var=loop_v,
    start=ops.ZERO,
    stop=ir.Const(2, Int64),
    step=ops.ONE,
    body=[Const(acc_next, ops.prim("add", (acc_iter, phi_res), Float32))],
    carries=(LoopCarry(init=phi_res, iter_arg=acc_iter, next_val=acc_next, result=acc_res),),
  )

  orig_block = [m_stmt, r_stmt, rec_stmt, e_stmt, lit_stmt, sc_stmt, if_stmt, for_stmt]
  sm: dict[int, ir.Expr] = {}
  cloned = clone_ssa_block(orig_block, {}, sm, suffix="_cl")

  assert len(cloned) == len(orig_block)
  assert isinstance(sm[acc_res.uid], Val) and sm[acc_res.uid].uid != acc_res.uid
  # Verify Expand's cloned flat_result TensorType remapped its shape dim to cloned total_result
  cloned_exp = cloned[3]
  assert isinstance(cloned_exp, Expand)
  assert isinstance(cloned_exp.flat_result, Val)
  assert isinstance(cloned_exp.flat_result.ty, TensorType)
  assert cloned_exp.flat_result.ty.shape[0] is cloned_exp.total_result

  fn = Function("cloned_all_ops", [n_dim, x, flag], cloned, [sm[acc_res.uid]])
  verify_ssa(fn, "test_clone_all_ops")


def test_ssa_rematerialize_expanding_map_across_for_range():
  m_dim = ir.Var("M", Int64)
  n_dim = ir.Var("N", Int64)
  d_dim = ir.Var("D", Int64)
  x = Val("x", TensorType(Float32, (m_dim, d_dim)))
  y = Val("y", TensorType(Float32, (n_dim, d_dim)))

  # Expanding pairwise map C[i, j] = sum_k (x[i, k] - y[j, k])^2
  i, j, k = ir.Var("i", Int64), ir.Var("j", Int64), ir.Var("k", Int64)
  diff = ops.prim("sub", (TensorGet(x, (i, k)), TensorGet(y, (j, k))), Float32)
  sq = Val("sq", Float32)
  d2_v = Val("d2", Float32)
  c_val = Val("c", TensorType(Float32, (m_dim, n_dim)))
  c_map = Map(
    shape=(m_dim, n_dim),
    indices=(i, j),
    body=[
      Reduce(
        shape=(d_dim,),
        indices=(k,),
        folds=(_simple_add_fold(sq),),
        body=[Const(sq, ops.prim("mul", (diff, diff), Float32))],
        results=(d2_v,),
      )
    ],
    results=(c_val,),
    yields=(d2_v,),
  )

  # Inside a ForRange, consume C along row axis (axis=1) AND col axis (axis=0)
  u_init = Val("u0", TensorType(Float32, (m_dim,)))
  u_it = Val("u_it", TensorType(Float32, (m_dim,)))
  u_out = Val("u_out", TensorType(Float32, (m_dim,)))
  t_var = ir.Var("t", Int64)

  # Row sum: r[i] = sum_j (c[i, j] + u[i])
  ri, rj = ir.Var("ri", Int64), ir.Var("rj", Int64)
  r_acc = Val("r_acc", Float32)
  r_val = Val("r_val", TensorType(Float32, (m_dim,)))
  row_map = Map(
    shape=(m_dim,),
    indices=(ri,),
    body=[
      Reduce(
        shape=(n_dim,),
        indices=(rj,),
        folds=(_simple_add_fold(ops.prim("add", (TensorGet(c_val, (ri, rj)), TensorGet(u_it, (ri,))), Float32)),),
        body=[],
        results=(r_acc,),
      )
    ],
    results=(r_val,),
    yields=(r_acc,),
  )

  # Col sum: col[j] = sum_i c[i, j]
  ci, cj = ir.Var("ci", Int64), ir.Var("cj", Int64)
  c_acc = Val("c_acc", Float32)
  col_val = Val("col_val", TensorType(Float32, (n_dim,)))
  col_map = Map(
    shape=(n_dim,),
    indices=(cj,),
    body=[
      Reduce(
        shape=(m_dim,),
        indices=(ci,),
        folds=(_simple_add_fold(TensorGet(c_val, (ci, cj))),),
        body=[],
        results=(c_acc,),
      )
    ],
    results=(col_val,),
    yields=(c_acc,),
  )

  loop = ForRange(
    var=t_var,
    start=ops.ZERO,
    stop=ir.Const(2, Int64),
    step=ops.ONE,
    body=[row_map, col_map],
    carries=(LoopCarry(init=u_init, iter_arg=u_it, next_val=r_val, result=u_out),),
  )

  fn = Function(
    "remat_loop_test",
    [m_dim, n_dim, d_dim, x, y],
    [c_map, LiteralTensor(u_init, zero=True), loop],
    [u_out],
    dim_samples={m_dim.uid: 1024, n_dim.uid: 1024, d_dim.uid: 16},
  )
  verify_ssa(fn, "before remat")

  changed = ssa_rematerialize_expanding_maps(fn)
  assert changed
  verify_ssa(fn, "after remat")
  # The (M, N) map C must be completely eliminated!
  assert c_map not in fn.body
  assert count_ssa_uses(fn).get(c_val.uid, 0) == 0

  # Idempotent under ssa_algebraic_simplify
  ssa_algebraic_simplify(fn)
  verify_ssa(fn, "after simplify")
