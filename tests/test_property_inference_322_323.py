"""Regression tests for GitHub Issues #322 and #323:

- Issue #323: Algebraic/symbolic identity synthesis for arbitrary polynomial/affine/rational
  combiner payloads and multi-leaf (>4 coupled leaves) combiners.
- Issue #322: Passing complete pairwise `combine_expr` payloads to `infer_semiring_ir`
  across `reassociate.py`, `index_network.py`, `algebraic_graph.py`, `algebraic_properties.py`,
  and `algebraic_rewrites.py`, and retaining/emitting custom binary `mul` payloads during
  contraction planning and reassociation.
"""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import BufType, Float64, Int64, UInt64
from parakeet.syntax import ir, ops
from parakeet.transforms import reassociate, verify
from parakeet.transforms.algebraic_graph import ReduceExpr
from parakeet.transforms.algebraic_properties import (
  BinaryOpSpec,
  analyze_combiner_ir,
  binary_ops_equivalent_ir,
  infer_semiring_ir,
)
from parakeet.transforms.lowering import row_major_index


def _alloc_lines(ir_text: str) -> list[str]:
  return [line.strip() for line in ir_text.splitlines() if "alloc(" in line]


# ---------------------------------------------------------------------------
# Issue #323: Symbolic identity inference beyond fixed {0, 1}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("c", [1, -7, 42, -12345])
def test_issue_323_shifted_addition_int64_identities(c: int):
  """For any constant c, F(a, b) = a + b + c on Int64 has exact identity -c."""
  a, b = ir.Var("a", Int64), ir.Var("b", Int64)
  out = ops.prim("add", (ops.prim("add", (a, b), Int64), ir.Const(c, Int64)), Int64)
  laws = analyze_combiner_ir([], [a], [b], [out])
  assert len(laws) == 1
  law = laws[0]
  assert law.associative and law.commutative
  assert law.identity == (-c,)
  assert isinstance(law.identity[0], int)


@pytest.mark.parametrize("c", [0.25, -3.5, 17.125])
def test_issue_323_shifted_addition_float64_identities(c: float):
  """For any float constant c, F(a, b) = a + b + c on Float64 has exact identity -c."""
  a, b = ir.Var("a", Float64), ir.Var("b", Float64)
  out = ops.prim("add", (ops.prim("add", (a, b), Float64), ir.Const(c, Float64)), Float64)
  laws = analyze_combiner_ir([], [a], [b], [out])
  assert len(laws) == 1
  law = laws[0]
  assert law.associative and law.commutative
  assert law.identity == (-c,)
  assert isinstance(law.identity[0], float)


def test_issue_323_scaled_multiplication_and_conjugate_polynomial_identities():
  """Algebraic identity solving for k*a*b, (a - c)*(b - c) + c, a*b + a + b, and rational combiners."""
  # 2.0 * a * b -> e = 0.5 on Float64
  s_mul2 = par.inspect_algebraic_properties(lambda a, b: 2.0 * a * b, 1.5, 2.5)
  assert s_mul2.is_associative and s_mul2.is_commutative
  assert s_mul2.combiner_laws[0].identity == (0.5,)

  # -0.25 * a * b -> e = -4.0 on Float64
  s_mul_neg = par.inspect_algebraic_properties(lambda a, b: -0.25 * a * b, 1.5, 2.5)
  assert s_mul_neg.is_associative and s_mul_neg.is_commutative
  assert s_mul_neg.combiner_laws[0].identity == (-4.0,)

  # (a - 3) * (b - 3) + 3 -> e = 4 on Int64
  a_i, b_i = ir.Var("a", Int64), ir.Var("b", Int64)
  c3 = ir.Const(3, Int64)
  conj = ops.prim(
    "add",
    (ops.prim("mul", (ops.prim("sub", (a_i, c3), Int64), ops.prim("sub", (b_i, c3), Int64)), Int64), c3),
    Int64,
  )
  laws_conj = analyze_combiner_ir([], [a_i], [b_i], [conj])
  assert len(laws_conj) == 1
  assert laws_conj[0].associative and laws_conj[0].commutative
  assert laws_conj[0].identity == (4,)

  # x * y + x + y on Int64 -> e = 0
  s_smul = par.inspect_algebraic_properties(lambda x, y: x * y + x + y, np.int64(2), np.int64(3))
  assert s_smul.is_associative and s_smul.is_commutative
  assert s_smul.combiner_laws[0].identity == (0,)

  # Probabilistic OR: a + b - 2.0 * a * b -> e = 0.0
  s_por = par.inspect_algebraic_properties(lambda a, b: a + b - 2.0 * a * b, 0.25, 0.5)
  assert s_por.is_associative and s_por.is_commutative
  assert s_por.combiner_laws[0].identity == (0.0,)

  # Rational Mobius addition: (a + b) / (1.0 + a * b) -> e = 0.0
  s_mob = par.inspect_algebraic_properties(lambda a, b: (a + b) / (1.0 + a * b), 0.25, 0.5)
  assert s_mob.is_associative and s_mob.is_commutative
  assert s_mob.combiner_laws[0].identity == (0.0,)

  # Unsigned Int64 wraparound: a + b - 5 -> e = 5, and a + b + 1 -> e = 2**64 - 1 (exact mod 2**64!)
  au, bu = ir.Var("au", UInt64), ir.Var("bu", UInt64)
  sub5 = ops.prim("sub", (ops.prim("add", (au, bu), UInt64), ir.Const(5, UInt64)), UInt64)
  add1 = ops.prim("add", (ops.prim("add", (au, bu), UInt64), ir.Const(1, UInt64)), UInt64)
  assert analyze_combiner_ir([], [au], [bu], [sub5])[0].identity == (5,)
  assert analyze_combiner_ir([], [au], [bu], [add1])[0].identity == ((1 << 64) - 1,)


def test_issue_323_shifted_semiring_identities():
  """infer_semiring_ir reports add_identity=-1, mul_identity=0, annihilator=-1 for (a+b+1, x*y+x+y)."""
  fa, fb, fr = ir.Var("a", Int64), ir.Var("b", Int64), ir.Var("r", Int64)
  shifted_add_combined = ops.prim("add", (ops.prim("add", (fa, fb), Int64), ir.Const(1, Int64)), Int64)
  fold = ir.Fold(fr, fa, fa, fb, [], shifted_add_combined, ir.Const(-1, Int64), None, None)

  x, y = ir.Var("x", Int64), ir.Var("y", Int64)
  shifted_mul = ops.prim("add", (ops.prim("add", (ops.prim("mul", (x, y), Int64), x), Int64), y), Int64)

  sr = infer_semiring_ir(fold, elt=Int64, combine_expr=shifted_mul, lhs_var=x, rhs_var=y)
  assert sr is not None
  assert sr.left_distributive and sr.right_distributive
  assert sr.mul_associative and sr.mul_commutative
  assert sr.add_identity == -1
  assert sr.mul_identity == 0
  assert sr.annihilator == -1


def test_issue_323_more_than_four_coupled_leaves():
  """Identity synthesis works cleanly for >4 coupled leaves via exact symbolic solving (no 4-leaf cutoff)."""

  # 6-leaf conjugated affine composition:
  # phi(s, t0..t4) = (2*s, t0+5, ..., t4+5), so identity is (0.5, -5.0, -5.0, -5.0, -5.0, -5.0)
  def shifted_affine_6(a, b):
    s1, t0, t1, t2, t3, t4 = a
    s2, u0, u1, u2, u3, u4 = b
    k = 2.0 * s2
    return (
      k * s1,
      k * (t0 + 5.0) + u0,
      k * (t1 + 5.0) + u1,
      k * (t2 + 5.0) + u2,
      k * (t3 + 5.0) + u3,
      k * (t4 + 5.0) + u4,
    )

  s6 = par.inspect_algebraic_properties(
    shifted_affine_6,
    (1.0, 1.0, 2.0, 3.0, 4.0, 5.0),
    (0.5, -1.0, 0.5, 1.5, -2.0, 3.0),
  )
  assert s6.is_associative and not s6.is_commutative
  assert len(s6.combiner_laws) == 1
  assert s6.combiner_laws[0].identity == (0.5, -5.0, -5.0, -5.0, -5.0, -5.0)

  # 6-leaf guarded Welford (count + 2 channels of (mean, m2) + cross-covariance)
  def welford_cov_6(a, b):
    na, mxa, m2xa, mya, m2ya, cxy_a = a
    nb, mxb, m2xb, myb, m2yb, cxy_b = b
    n = na + nb
    dx = mxb - mxa
    dy = myb - mya
    mx = mxa + dx * (nb / n) if n > 0.0 else 0.0
    my = mya + dy * (nb / n) if n > 0.0 else 0.0
    w = na * nb / n if n > 0.0 else 0.0
    m2x = m2xa + m2xb + dx * dx * w if n > 0.0 else 0.0
    m2y = m2ya + m2yb + dy * dy * w if n > 0.0 else 0.0
    cxy = cxy_a + cxy_b + dx * dy * w if n > 0.0 else 0.0
    return (n, mx, m2x, my, m2y, cxy)

  # Unconstrained guarded Welford is rejected on signed counts; with proven positive count (field 0 > 0),
  # exact symbolic identity synthesis finds (0.0,)*6 across all 6 coupled leaves!
  sw6_unconstrained = par.inspect_algebraic_properties(
    welford_cov_6,
    (2.0, 1.0, 0.5, 3.0, 1.5, 0.25),
    (3.0, 2.0, 1.0, 1.0, 0.5, -0.5),
  )
  assert not sw6_unconstrained.is_associative

  from parakeet.transforms.algebraic_properties import _elaborate_no_jit

  el_w6, _, _ = _elaborate_no_jit(
    welford_cov_6,
    ((2.0, 1.0, 0.5, 3.0, 1.5, 0.25), (3.0, 2.0, 1.0, 1.0, 0.5, -0.5)),
    {},
  )
  fn_w6 = el_w6.function
  body_w6 = [st for st in fn_w6.body if not isinstance(st, (ir.ReleaseScope, ir.Comment, ir.Incref, ir.Release))]
  laws_w6 = analyze_combiner_ir(
    body_w6, list(fn_w6.params[:6]), list(fn_w6.params[6:]), list(fn_w6.results), positive_fields={0}
  )
  assert len(laws_w6) == 1
  assert laws_w6[0].associative and laws_w6[0].commutative
  assert laws_w6[0].identity == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

  # 9-leaf coupled 3x3 matrix multiplication -> exact 3x3 identity matrix!
  def matmul_3x3(a, b):
    a00, a01, a02, a10, a11, a12, a20, a21, a22 = a
    b00, b01, b02, b10, b11, b12, b20, b21, b22 = b
    return (
      a00 * b00 + a01 * b10 + a02 * b20,
      a00 * b01 + a01 * b11 + a02 * b21,
      a00 * b02 + a01 * b12 + a02 * b22,
      a10 * b00 + a11 * b10 + a12 * b20,
      a10 * b01 + a11 * b11 + a12 * b21,
      a10 * b02 + a11 * b12 + a12 * b22,
      a20 * b00 + a21 * b10 + a22 * b20,
      a20 * b01 + a21 * b11 + a22 * b21,
      a20 * b02 + a21 * b12 + a22 * b22,
    )

  sm9 = par.inspect_algebraic_properties(
    matmul_3x3,
    (1.0, 2.0, 3.0, 0.5, 1.0, -1.0, 2.0, 0.0, 1.0),
    (0.0, 1.0, 0.5, -1.0, 2.0, 1.0, 1.0, -0.5, 2.0),
  )
  assert sm9.is_associative and not sm9.is_commutative
  assert len(sm9.combiner_laws) == 1
  assert sm9.combiner_laws[0].identity == (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


def test_issue_323_combiners_without_identity():
  """Associative semigroups that genuinely have no identity in their dtype must report identity=None."""
  # Left-zero semigroup: F(a, b) = a
  s_left = par.inspect_algebraic_properties(lambda a, b: a, 1.0, 2.0)
  assert s_left.is_associative
  assert s_left.combiner_laws[0].identity is None

  # Constant semigroup: F(a, b) = 0.0
  s_const = par.inspect_algebraic_properties(lambda a, b: 0.0, 1.0, 2.0)
  assert s_const.is_associative
  assert s_const.combiner_laws[0].identity is None

  # 2 * a * b on Int64: 1/2 is not representable in Int64 -> identity must be None
  a, b = ir.Var("a", Int64), ir.Var("b", Int64)
  mul2_i = ops.prim("mul", (ir.Const(2, Int64), ops.prim("mul", (a, b), Int64)), Int64)
  law_mul2_i = analyze_combiner_ir([], [a], [b], [mul2_i])[0]
  assert law_mul2_i.associative and law_mul2_i.commutative
  assert law_mul2_i.identity is None

  # Coupled semigroup with one non-unit component: (a[0], a[1] + b[1])
  s_semi = par.inspect_algebraic_properties(lambda x, y: (x[0], x[1] + y[1]), (1.0, 2.0), (3.0, 4.0))
  assert s_semi.is_associative
  assert any(law.identity is None for law in s_semi.combiner_laws)


# ---------------------------------------------------------------------------
# Issue #322: Complete binary combine_expr across planners & inspection
# ---------------------------------------------------------------------------


def _shifted_add(a, b):
  return a + b + np.int64(1)


def _shifted_mul(x, y):
  return x * y + x + y


def _conj3_add(a, b):
  return a + b - np.int64(3)


def _conj3_mul(x, y):
  return (x - np.int64(3)) * (y - np.int64(3)) + np.int64(3)


def _double_mul_as_add(x, y):
  p = x * y
  return p + p


@par.jit
def shifted_semiring_chain(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(_shifted_add, par.imap(lambda r: _shifted_mul(A[i, r], B[r, k]), R), init=np.int64(-1)),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(_shifted_add, par.imap(lambda k: _shifted_mul(T[i, k], C[k, j]), K), init=np.int64(-1)),
    (M, N),
  )


@par.jit
def shifted_semiring_single_3tensor(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  return par.imap(
    lambda i, j: par.reduce(
      _shifted_add,
      par.imap(lambda r, k: _shifted_mul(_shifted_mul(A[i, r], B[r, k]), C[k, j]), (R, K)),
      init=np.int64(-1),
    ),
    (M, N),
  )


@par.jit
def shifted_semiring_marginal(A, B):
  M, K = A.shape
  _, N = B.shape
  S = par.imap(
    lambda i, j: par.reduce(_shifted_add, par.imap(lambda k: _shifted_mul(A[i, k], B[k, j]), K), init=np.int64(-1)),
    (M, N),
  )
  return par.imap(lambda i: par.reduce(_shifted_add, par.imap(lambda j: S[i, j], N), init=np.int64(-1)), (M,))


@par.jit
def mixed_op_double_mul_chain(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(par.add, par.imap(lambda r: _double_mul_as_add(A[i, r], B[r, k]), R), init=0.0),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(par.add, par.imap(lambda k: _double_mul_as_add(T[i, k], C[k, j]), K), init=0.0),
    (M, N),
  )


@par.jit
def conj3_semiring_chain(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(_conj3_add, par.imap(lambda r: _conj3_mul(A[i, r], B[r, k]), R), init=np.int64(3)),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(_conj3_add, par.imap(lambda k: _conj3_mul(T[i, k], C[k, j]), K), init=np.int64(3)),
    (M, N),
  )


@par.jit
def nondistrib_shifted_add_mul_plus_1(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(_shifted_add, par.imap(lambda r: A[i, r] * B[r, k] + np.int64(1), R), init=np.int64(-1)),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(_shifted_add, par.imap(lambda k: T[i, k] * C[k, j] + np.int64(1), K), init=np.int64(-1)),
    (M, N),
  )


@par.jit
def nondistrib_add_left_only(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(par.add, par.imap(lambda r: A[i, r] * B[r, k] + A[i, r], R), init=0.0),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(par.add, par.imap(lambda k: T[i, k] * C[k, j] + T[i, k], K), init=0.0),
    (M, N),
  )


@par.jit
def nondistrib_shifted_add_plain_mul(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(_shifted_add, par.imap(lambda r: A[i, r] * B[r, k], R), init=np.int64(-1)),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(_shifted_add, par.imap(lambda k: T[i, k] * C[k, j], K), init=np.int64(-1)),
    (M, N),
  )


@par.jit
def mismatched_custom_mul_chain(A, B, C):
  M, R = A.shape
  _, K = B.shape
  _, N = C.shape
  T = par.imap(
    lambda i, k: par.reduce(par.add, par.imap(lambda r: _double_mul_as_add(A[i, r], B[r, k]), R), init=0.0),
    (M, K),
  )
  return par.imap(
    lambda i, j: par.reduce(
      par.add,
      par.imap(lambda k: T[i, k] * C[k, j] + T[i, k] * C[k, j] + T[i, k] * C[k, j], K),
      init=0.0,
    ),
    (M, N),
  )


def _ref_shifted_matmul(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
  # Under phi(v) = v + 1, shifted matmul is phi^-1(phi(X) @ phi(Y))
  return ((X + 1) @ (Y + 1)) - 1


def test_issue_322_static_inspection_and_algebraic_graph():
  """inspect_algebraic_properties and algebraic_graph recognize the full shifted semiring expression."""
  rng = np.random.default_rng(322)
  A = rng.integers(-3, 4, size=(4, 5), dtype=np.int64)
  B = rng.integers(-3, 4, size=(5, 6), dtype=np.int64)
  C = rng.integers(-3, 4, size=(6, 3), dtype=np.int64)

  summary = par.inspect_algebraic_properties(shifted_semiring_chain, A, B, C)
  assert len(summary.semirings) >= 1
  sr = summary.semirings[0]
  assert sr.add_identity == -1
  assert sr.mul_identity == 0
  assert sr.annihilator == -1
  assert sr.left_distributive and sr.right_distributive
  assert sr.mul_associative and sr.mul_commutative

  # AlgebraicGraph ReduceExpr nodes must also carry the inferred semiring
  g = summary.graph
  red_nodes = [n for n in g.nodes.values() if isinstance(n, ReduceExpr)]
  assert len(red_nodes) == 2
  assert all(
    n.semiring is not None and n.semiring.add_identity == -1 and n.semiring.mul_identity == 0 for n in red_nodes
  )

  # Non-distributive counterexample must NOT report any semiring in summary or graph
  bad_summary = par.inspect_algebraic_properties(nondistrib_shifted_add_mul_plus_1, A, B, C)
  assert bad_summary.semirings == ()
  bad_reds = [n for n in bad_summary.graph.nodes.values() if isinstance(n, ReduceExpr)]
  assert all(n.semiring is None for n in bad_reds)


def test_issue_322_shifted_semiring_gve_planner_and_exact_runtime():
  """Shifted semiring (a + b + 1, x * y + x + y) is planned by GVE and matches exact Int64 math."""
  rng = np.random.default_rng(3220)
  # Dimensions chosen so A @ (B @ C) (R*K*N + M*R*N = 8*48*6 + 24*8*6 = 3456)
  # is much cheaper than (A @ B) @ C (M*R*K + M*K*N = 24*8*48 + 24*48*6 = 16128)!
  A = rng.integers(-3, 4, size=(24, 8), dtype=np.int64)
  B = rng.integers(-3, 4, size=(8, 48), dtype=np.int64)
  C = rng.integers(-3, 4, size=(48, 6), dtype=np.int64)
  ref = _ref_shifted_matmul(_ref_shifted_matmul(A, B), C)

  for fn in (shifted_semiring_chain, shifted_semiring_single_3tensor):
    with par.options(backend="c", bounds_check=True, verify=True):
      spec = fn.specialize(A, B, C)
      assert any(g.chosen == (0, (1, 2)) for g in spec.function.order_guards), fn.fn.__name__
      allocs = _alloc_lines(spec.ir)
      assert any("factor_" in ln for ln in allocs), (fn.fn.__name__, allocs)
      got = fn(A, B, C)
      np.testing.assert_array_equal(got, ref)

  # Marginal pushdown: (A (x) B) reduced over axis=1 should eliminate the M x N intermediate!
  with par.options(backend="c", bounds_check=True, verify=True):
    spec_m = shifted_semiring_marginal.specialize(A, B)
    assert "marg_b" in spec_m.ir
    ref_m = np.sum((A + 1) @ (B + 1), axis=1) - 1
    np.testing.assert_array_equal(shifted_semiring_marginal(A, B), ref_m)


def test_issue_322_reassociate_pass_directly_on_shifted_semiring():
  """reassociate_contractions directly recognizes, reassociates, and emits custom x*y + x + y payloads."""
  fn_scope = ir.Scope("fn")
  m_v, r_v, k_v, n_v = ir.Var("M", ops.I), ir.Var("R", ops.I), ir.Var("K", ops.I), ir.Var("N", ops.I)
  a_buf = ir.Var("A", BufType(Int64))
  b_buf = ir.Var("B", BufType(Int64))
  c_buf = ir.Var("C", BufType(Int64))
  t_buf = ir.Var("T", BufType(Int64))
  y_buf = ir.Var("Y", BufType(Int64))
  fn_scope.owned.extend([t_buf, y_buf])

  def _shifted_fold(res: ir.Var, val: ir.Expr) -> ir.Fold:
    fa, fb = ir.Var("fa", Int64), ir.Var("fb", Int64)
    comb = ops.prim("add", (ops.prim("add", (fa, fb), Int64), ir.Const(1, Int64)), Int64)
    return ir.Fold(res, val, fa, fb, [], comb, ir.Const(-1, Int64), None, None)

  # T[i, k] = (+) _r (A[i, r] * B[r, k] + A[i, r] + B[r, k])
  t_scope = ir.Scope("loop", fn_scope)
  t_rscope = ir.Scope("loop", t_scope)
  ti, tk, tr = ir.Var("ti", ops.I), ir.Var("tk", ops.I), ir.Var("tr", ops.I)
  la = ir.Var("la", Int64)
  lb = ir.Var("lb", Int64)
  t_mul = ir.Var("tmul", Int64)
  t_res = ir.Var("tres", Int64)
  t_rbody = [
    ir.Assign(la, ir.Load(a_buf, row_major_index((ti, tr), (m_v, r_v)))),
    ir.Assign(lb, ir.Load(b_buf, row_major_index((tr, tk), (r_v, k_v)))),
    ir.Assign(t_mul, ops.prim("add", (ops.prim("add", (ops.prim("mul", (la, lb), Int64), la), Int64), lb), Int64)),
  ]
  t_red = ir.IndexReduce((r_v,), (tr,), t_rbody, [_shifted_fold(t_res, t_mul)], t_rscope, t_scope)
  t_map = ir.IndexMap(
    (m_v, k_v),
    (ti, tk),
    [t_red, ir.Store(t_buf, row_major_index((ti, tk), (m_v, k_v)), t_res), ir.ReleaseScope(t_scope)],
    t_scope,
  )

  # Y[i, j] = (+) _k (T[i, k] * C[k, j] + T[i, k] + C[k, j])
  y_scope = ir.Scope("loop", fn_scope)
  y_rscope = ir.Scope("loop", y_scope)
  yi, yj, yk = ir.Var("yi", ops.I), ir.Var("yj", ops.I), ir.Var("yk", ops.I)
  lt = ir.Var("lt", Int64)
  lc = ir.Var("lc", Int64)
  y_mul = ir.Var("ymul", Int64)
  y_res = ir.Var("yres", Int64)
  y_rbody = [
    ir.Assign(lt, ir.Load(t_buf, row_major_index((yi, yk), (m_v, k_v)))),
    ir.Assign(lc, ir.Load(c_buf, row_major_index((yk, yj), (k_v, n_v)))),
    ir.Assign(y_mul, ops.prim("add", (ops.prim("add", (ops.prim("mul", (lt, lc), Int64), lt), Int64), lc), Int64)),
  ]
  y_red = ir.IndexReduce((k_v,), (yk,), y_rbody, [_shifted_fold(y_res, y_mul)], y_rscope, y_scope)
  y_map = ir.IndexMap(
    (m_v, n_v),
    (yi, yj),
    [y_red, ir.Store(y_buf, row_major_index((yi, yj), (m_v, n_v)), y_res), ir.ReleaseScope(y_scope)],
    y_scope,
  )

  fn = ir.Function(
    "shifted_reassoc_direct",
    [
      ir.ArrayParam(a_buf, ir.Var("ao", ops.I), (m_v, r_v), None),
      ir.ArrayParam(b_buf, ir.Var("bo", ops.I), (r_v, k_v), None),
      ir.ArrayParam(c_buf, ir.Var("co", ops.I), (k_v, n_v), None),
    ],
    [
      ir.Alloc(t_buf, ops.imul(m_v, k_v)),
      t_map,
      ir.Alloc(y_buf, ops.imul(m_v, n_v)),
      y_map,
      ir.Release(t_buf),
      ir.Incref(y_buf),
    ],
    [ir.ArrayResult(y_buf, ops.ZERO, (m_v, n_v), (n_v, ops.ONE), Int64)],
    fn_scope,
  )
  verify.verify(fn, "before_reassoc")
  reassociate.reassociate_contractions(fn, par.config)
  verify.verify(fn, "after_reassoc")

  # Must emit runtime-guarded reassociated branch with `reassoc_m` and preserve custom mul (contains `mul` AND `add`!)
  ir_text = str(fn)
  assert "reassoc_m" in ir_text
  reassoc_ifs = [s for s in fn.body if isinstance(s, ir.If)]
  assert len(reassoc_ifs) == 1
  reassoc_maps = [s for s in reassoc_ifs[0].then if isinstance(s, ir.IndexMap)]
  assert len(reassoc_maps) == 2
  # Verify both reassociated reductions actually compute `x * y + x + y` (NOT bare `ops.prim("add", ...)`)
  for rmap in reassoc_maps:
    reds = [s for s in rmap.body if isinstance(s, ir.IndexReduce)]
    assert len(reds) == 1
    body_ops = {
      n.op for st in reds[0].body for ex in ir.stmt_exprs(st) for n in ir.walk_expr(ex) if isinstance(n, ir.Prim)
    }
    assert {"mul", "add"} <= body_ops


def test_issue_322_reassociate_end_to_end_runtime_without_gve(monkeypatch):
  """When index_network and algebraic_rewrites are bypassed, reassociate_contractions handles the
  shifted semiring end-to-end and executes with bit-for-bit Int64 numerical equivalence."""
  from parakeet.transforms import pipeline as _pipeline

  filtered = [
    (name, fn) for name, fn in _pipeline.PASSES if name not in ("index network planning", "algebraic graph rewrites")
  ]
  monkeypatch.setattr(_pipeline, "PASSES", filtered)

  @par.jit
  def shifted_reassoc_only(A, B, C):
    M, R = A.shape
    _, K = B.shape
    _, N = C.shape
    T = par.imap(
      lambda i, k: par.reduce(_shifted_add, par.imap(lambda r: _shifted_mul(A[i, r], B[r, k]), R), init=np.int64(-1)),
      (M, K),
    )
    return par.imap(
      lambda i, j: par.reduce(_shifted_add, par.imap(lambda k: _shifted_mul(T[i, k], C[k, j]), K), init=np.int64(-1)),
      (M, N),
    )

  rng = np.random.default_rng(3229)
  A = rng.integers(-3, 4, size=(24, 8), dtype=np.int64)
  B = rng.integers(-3, 4, size=(8, 48), dtype=np.int64)
  C = rng.integers(-3, 4, size=(48, 6), dtype=np.int64)
  ref = _ref_shifted_matmul(_ref_shifted_matmul(A, B), C)

  with par.options(backend="c", bounds_check=True, verify=True):
    spec = shifted_reassoc_only.specialize(A, B, C)
    assert "reassoc_m" in spec.ir
    got = shifted_reassoc_only(A, B, C)
    np.testing.assert_array_equal(got, ref)


def test_issue_322_mixed_operator_distributive_expressions():
  """Mixed-operator distributive payloads (x*y + x*y under +, and conjugate (x-3)*(y-3)+3 under a+b-3)
  are planned by GVE and match exact numerical results."""
  rng = np.random.default_rng(3221)
  Af = rng.normal(size=(20, 6)).astype(np.float64)
  Bf = rng.normal(size=(6, 40)).astype(np.float64)
  Cf = rng.normal(size=(40, 5)).astype(np.float64)
  # T = 2 * (A @ B), Y = 2 * (T @ C) = 4 * (A @ B @ C)
  ref_f = 4.0 * ((Af @ Bf) @ Cf)

  with par.options(backend="c", bounds_check=True, verify=True):
    spec_f = mixed_op_double_mul_chain.specialize(Af, Bf, Cf)
    assert any(g.chosen == (0, (1, 2)) for g in spec_f.function.order_guards)
    np.testing.assert_allclose(mixed_op_double_mul_chain(Af, Bf, Cf), ref_f, rtol=1e-11, atol=1e-11)

  # Conjugate semiring under phi(v) = v - 3: phi(a (+) b) = phi(a) + phi(b), phi(x (x) y) = phi(x) * phi(y)
  Ai = rng.integers(-3, 5, size=(20, 6), dtype=np.int64)
  Bi = rng.integers(-3, 5, size=(6, 40), dtype=np.int64)
  Ci = rng.integers(-3, 5, size=(40, 5), dtype=np.int64)
  ref_i = (((Ai - 3) @ (Bi - 3)) @ (Ci - 3)) + 3

  with par.options(backend="c", bounds_check=True, verify=True):
    spec_i = conj3_semiring_chain.specialize(Ai, Bi, Ci)
    assert any(g.chosen == (0, (1, 2)) for g in spec_i.function.order_guards)
    np.testing.assert_array_equal(conj3_semiring_chain(Ai, Bi, Ci), ref_i)


def test_issue_322_nondistributive_and_nonassociative_counterexamples():
  """Non-distributive, non-associative, and mismatched custom payloads must NOT be falsely planned."""
  rng = np.random.default_rng(3222)
  Ai = rng.integers(-3, 4, size=(16, 6), dtype=np.int64)
  Bi = rng.integers(-3, 4, size=(6, 32), dtype=np.int64)
  Ci = rng.integers(-3, 4, size=(32, 4), dtype=np.int64)
  Af = rng.normal(size=(16, 6)).astype(np.float64)
  Bf = rng.normal(size=(6, 32)).astype(np.float64)
  Cf = rng.normal(size=(32, 4)).astype(np.float64)

  # 1. (a + b + 1, x * y + 1): NOT distributive
  with par.options(backend="c", bounds_check=True, verify=True):
    spec1 = nondistrib_shifted_add_mul_plus_1.specialize(Ai, Bi, Ci)
    assert spec1.function.order_guards == []
    assert "reassoc_m" not in spec1.ir
    # Naive reference: sum_r (A*B + 1) + (R - 1) for R terms under a+b+1 with init=-1:
    # Actually with init=-1, fold of R elements v_0..v_{R-1} under a+b+1 is sum(v_r) + (R - 1)!
    T1 = np.sum(Ai[:, :, None] * Bi[None, :, :] + 1, axis=1) + (Ai.shape[1] - 1)
    ref1 = np.sum(T1[:, :, None] * Ci[None, :, :] + 1, axis=1) + (Bi.shape[1] - 1)
    np.testing.assert_array_equal(nondistrib_shifted_add_mul_plus_1(Ai, Bi, Ci), ref1)

  # 2. (a + b, x * y + x): left-distributive only, NOT right-distributive
  with par.options(backend="c", bounds_check=True, verify=True):
    spec2 = nondistrib_add_left_only.specialize(Af, Bf, Cf)
    assert spec2.function.order_guards == []
    assert "reassoc_m" not in spec2.ir
    T2 = np.sum(Af[:, :, None] * Bf[None, :, :] + Af[:, :, None], axis=1)
    ref2 = np.sum(T2[:, :, None] * Cf[None, :, :] + T2[:, :, None], axis=1)
    np.testing.assert_allclose(nondistrib_add_left_only(Af, Bf, Cf), ref2, rtol=1e-11, atol=1e-11)

  # 3. (a + b + 1, x * y): ordinary mul does NOT distribute over shifted add
  with par.options(backend="c", bounds_check=True, verify=True):
    spec3 = nondistrib_shifted_add_plain_mul.specialize(Ai, Bi, Ci)
    assert spec3.function.order_guards == []
    assert "reassoc_m" not in spec3.ir
    T3 = np.sum(Ai[:, :, None] * Bi[None, :, :], axis=1) + (Ai.shape[1] - 1)
    ref3 = np.sum(T3[:, :, None] * Ci[None, :, :], axis=1) + (Bi.shape[1] - 1)
    np.testing.assert_array_equal(nondistrib_shifted_add_plain_mul(Ai, Bi, Ci), ref3)

  # 4. Mismatched custom mul payloads (2*x*y vs 3*x*y under +): both have mul_op="custom"
  #    and MUST NOT be falsely matched as the same semiring!
  x, y = ir.Var("x", Float64), ir.Var("y", Float64)
  op2 = BinaryOpSpec(ops.prim("mul", (ir.Const(2.0, Float64), ops.prim("mul", (x, y), Float64)), Float64), x, y)
  op3 = BinaryOpSpec(ops.prim("mul", (ir.Const(3.0, Float64), ops.prim("mul", (x, y), Float64)), Float64), x, y)
  assert not binary_ops_equivalent_ir(op2, op3, Float64)
  with par.options(backend="c", bounds_check=True, verify=True):
    spec4 = mismatched_custom_mul_chain.specialize(Af, Bf, Cf)
    assert spec4.function.order_guards == []
    assert "reassoc_m" not in spec4.ir
    ref4 = 6.0 * ((Af @ Bf) @ Cf)
    np.testing.assert_allclose(mismatched_custom_mul_chain(Af, Bf, Cf), ref4, rtol=1e-11, atol=1e-11)

  # 5. Distributive yet non-associative: h(x, y) = 2*x + 3*y over min
  fa, fb, fr = ir.Var("fa", Float64), ir.Var("fb", Float64), ir.Var("fr", Float64)
  f_min = ir.Fold(fr, fa, fa, fb, [], ops.prim("min", (fa, fb), Float64), ir.Const(float("inf"), Float64), "min", None)
  h_nonassoc = ops.prim(
    "add",
    (ops.prim("mul", (ir.Const(2.0, Float64), x), Float64), ops.prim("mul", (ir.Const(3.0, Float64), y), Float64)),
    Float64,
  )
  sr_na = infer_semiring_ir(f_min, elt=Float64, combine_expr=h_nonassoc, lhs_var=x, rhs_var=y)
  assert sr_na is not None
  assert sr_na.left_distributive and sr_na.right_distributive
  assert not sr_na.mul_associative
  assert not sr_na.mul_commutative
