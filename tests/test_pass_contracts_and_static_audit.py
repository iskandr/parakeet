"""Tests for zero-runtime-cost pass contracts, lightweight abstract interpretation,
static compiler invariant audits, and signed-vs-shape lattice soundness."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.ndtypes import Bool, BufType, Float32, Int64
from parakeet.shape_lattice import DimInfo
from parakeet.ssa import ir as ssa
from parakeet.syntax import ir, ops
from parakeet.transforms import contracts, pipeline
from parakeet.transforms.analysis import IndexFacts
from parakeet.transforms.contracts import (
  ALL_PASS_CONTRACTS,
  IR_PASS_CONTRACTS,
  SSA_PASS_CONTRACTS,
  abstract_interpret_ir,
  abstract_interpret_ssa,
  audit_compiler_invariants,
  check_ir_contract,
  check_ssa_contract,
)


# ---------------------------------------------------------------------------
# 1. Static compiler invariant audit (0 runtime cost)
# ---------------------------------------------------------------------------


def test_static_compiler_invariant_audit_zero_violations():
  """Every pass has a contract, DeviceHook IDs are unique, IR attribute accesses are valid,
  and no unsafe ``dim_info().lo >= 0 / == 0`` patterns exist across the compiler."""
  violations = audit_compiler_invariants()
  assert violations == [], "Static compiler invariant violations:\n" + "\n".join(violations)


# ---------------------------------------------------------------------------
# 2. Signed-vs-shape lattice soundness (prevents #706-class bugs)
# ---------------------------------------------------------------------------


@par.jit
def _signed_divmod_and_nonzero_check(x, d):
  # Exercises negative signed integers passing through Check(x != 0) and divmod normalization
  if d <= 0:
    raise ValueError("d must be positive")
  if x == 0:
    raise ValueError("x must be nonzero")
  n = 8
  out = np.empty(n, dtype=np.int64)
  for i in range(n):
    val = x * d + i
    out[i] = (val // d) * 100 + (val % d) + (x + 1)
  return out


def test_signed_dim_info_never_proves_negative_int_nonneg_or_positive():
  """IndexFacts.dim_info / is_proven_nonneg / is_proven_positive must never treat arbitrary
  signed integers as non-negative (preventing ``DIM_TOP.lo == 0`` leaks in ``x + 1`` or ``a - b``)."""
  facts = IndexFacts()
  x = ir.Var("x_signed", Int64)
  n = ir.Var("n_shape", Int64)
  facts.dim_facts[n.uid] = (DimInfo(0, None, 1), frozenset())

  assert facts.is_proven_nonneg(x) is False
  assert facts.is_proven_positive(x) is False
  assert facts.is_proven_positive(ops.iadd(x, ops.ONE)) is False
  assert facts.is_proven_nonneg(ops.isub(ops.const(2, Int64), ops.const(5, Int64))) is False
  # Subtraction 2 - 5 must NOT fold to exact 0 in dim_info!
  sub_info, _ = facts.dim_info(ops.isub(ops.const(2, Int64), ops.const(5, Int64)))
  assert sub_info.exact != 0

  # Check(x != 0) on an arbitrary signed variable MUST NOT upgrade x to >= 1!
  facts.record_stmt(ir.Check(ops.cmp("ne", x, ops.ZERO), ir.ErrorInfo("ValueError", "nz"), ()))
  assert facts.is_proven_nonneg(x) is False
  assert facts.is_proven_positive(x) is False

  # Check(n != 0) on a proven-nonneg shape dim DOES upgrade n to >= 1!
  assert facts.is_proven_nonneg(n) is True
  facts.record_stmt(ir.Check(ops.cmp("ne", n, ops.ZERO), ir.ErrorInfo("ValueError", "nz"), ()))
  assert facts.is_proven_positive(n) is True

  # End-to-end negative signed arithmetic verification
  with par.options(backend="multicore", num_threads=2, verify_contracts=True):
    got = np.asarray(_signed_divmod_and_nonzero_check(-5, 4))
  want = np.array([((-5 * 4 + i) // 4) * 100 + ((-5 * 4 + i) % 4) + (-4) for i in range(8)], dtype=np.int64)
  np.testing.assert_array_equal(got, want)


# ---------------------------------------------------------------------------
# 3. Fault-injection tests: prove pass contracts catch REAL injected bugs!
# ---------------------------------------------------------------------------


def _make_simple_map_fn(zero: bool = False) -> tuple[ir.Function, ir.Alloc, ir.IndexMap]:
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  i = ir.Var("i", Int64)
  m_sc = ir.Scope("map", sc)
  mp = ir.IndexMap((n,), (i,), [ir.Store(dst, i, ir.Load(src, i)), ir.ReleaseScope(m_sc)], m_sc)
  alloc = ir.Alloc(dst, n, zero=zero)
  fn = ir.Function(
    name="f",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (n,), (ops.ONE,), Float32)],
    body=[alloc, mp, ir.ReleaseScope(sc)],
    scope=sc,
  )
  return fn, alloc, mp


def test_contracts_catch_dropped_result_write_and_allow_np_empty():
  """Dropping a producer that initializes a result buffer fails the contract, while intentional np.empty stays clean."""
  fn, alloc, _mp = _make_simple_map_fn(zero=False)
  before = abstract_interpret_ir(fn)
  # Fault: silently drop the IndexMap that writes `dst`
  fn.body = [alloc, fn.body[-1]]
  after = abstract_interpret_ir(fn)
  with pytest.raises(InternalError, match="lost all writes/initialization"):
    check_ir_contract(IR_PASS_CONTRACTS["dead code"], before, after, fn)

  # Intentional np.empty(n): UNINIT before AND UNINIT after -> ZERO false positives!
  @par.jit
  def mk_empty(n):
    return np.empty(n, dtype=np.float32)

  with par.options(backend="c", verify_contracts=True):
    res = np.asarray(mk_empty(16))
  assert res.shape == (16,)


def test_contracts_catch_unsound_zero_elision():
  """Clearing Alloc.zero=True on a buffer read before overwrite (e.g. IndexScatter add) fails the contract."""
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  i = ir.Var("i", Int64)
  s_sc = ir.Scope("sc", sc)
  sct = ir.IndexScatter(
    (n,), (i,), [ir.ReleaseScope(s_sc)], n, i, [ir.ScatterUpdate(dst, ir.Load(src, i), "add")], s_sc
  )
  alloc = ir.Alloc(dst, n, zero=True)
  fn = ir.Function(
    name="bad_zero_elide",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (n,), (ops.ONE,), Float32)],
    body=[alloc, sct, ir.ReleaseScope(sc)],
    scope=sc,
  )
  before = abstract_interpret_ir(fn)
  # Fault: unsafely clear alloc.zero before scatter_add
  alloc.zero = False
  after = abstract_interpret_ir(fn)
  with pytest.raises(InternalError, match="uninitialized buffer"):
    check_ir_contract(ALL_PASS_CONTRACTS["elide dead zero allocs"], before, after, fn)


def test_contracts_catch_speculative_div_by_zero_hoist():
  """Hoisting an integer floordiv out of a ``d > 0`` guard fails the contract."""
  sc = ir.Scope("fn")
  x = ir.Var("x", Int64)
  d = ir.Var("d", Int64)
  out = ir.Var("out", Int64)
  fn = ir.Function(
    name="div_hoist",
    params=[x, d],
    results=[out],
    body=[
      ir.Assign(out, ops.ZERO),
      ir.If(ops.cmp("gt", d, ops.ZERO), [ir.Assign(out, ops.idiv(x, d))], []),
      ir.ReleaseScope(sc),
    ],
    scope=sc,
  )
  before = abstract_interpret_ir(fn)
  # Fault: hoist floordiv(x, d) outside the `d > 0` guard!
  q = ir.Var("q", Int64)
  fn.body = [
    ir.Assign(q, ops.idiv(x, d)),
    ir.Assign(out, ops.select(ops.cmp("gt", d, ops.ZERO), q, ops.ZERO)),
    ir.ReleaseScope(sc),
  ]
  after = abstract_interpret_ir(fn)
  with pytest.raises(InternalError, match="unguarded potentially-zero integer div/mod"):
    check_ir_contract(IR_PASS_CONTRACTS["normalize"], before, after, fn)


def test_contracts_catch_illegal_parallel_assign_scatter_and_dropped_dim_guards():
  """Setting parallel=True on op='assign' scatter or dropping dim_guards fails IR and SSA contracts."""
  # 1. IR IndexScatter(op="assign", parallel=True)
  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  src = ir.Var("src", BufType(Float32))
  dst = ir.Var("dst", BufType(Float32))
  i = ir.Var("i", Int64)
  s_sc = ir.Scope("sc", sc)
  sct = ir.IndexScatter(
    (n,),
    (i,),
    [ir.ReleaseScope(s_sc)],
    n,
    i,
    [ir.ScatterUpdate(dst, ir.Load(src, i), "assign", associative=False, commutative=False)],
    s_sc,
    parallel=False,
  )
  fn = ir.Function(
    name="bad_par_assign",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[ir.ArrayResult(dst, ops.ZERO, (n,), (ops.ONE,), Float32)],
    body=[ir.Alloc(dst, n, zero=True), sct, ir.ReleaseScope(sc)],
    scope=sc,
  )
  fn.dim_guards.add((0, 0, "guard"))
  before = abstract_interpret_ir(fn)
  sct.parallel = True
  fn.dim_guards.clear()
  after = abstract_interpret_ir(fn)
  with pytest.raises(InternalError, match="ordering/parallelism violation.*dropped committed dim_guards"):
    check_ir_contract(IR_PASS_CONTRACTS["normalize"], before, after, fn)

  # 2. SSA Scatter(op="assign", parallel=True)
  n_s = ir.Var("n_s", Int64)
  src_v = ssa.Val("src", ssa.TensorType(Float32, (n_s,)))
  init_v = ssa.Val("init", ssa.TensorType(Float32, (n_s,)))
  out_v = ssa.Val("out", ssa.TensorType(Float32, (n_s,)))
  iv = ir.Var("iv", Int64)
  s_sc_stmt = ssa.Scatter(
    shape=(n_s,),
    indices=(iv,),
    updates=(ssa.ScatterUpdate(ssa.TensorGet(src_v, (iv,)), "assign", associative=False, commutative=False),),
    dests=(iv,),
    init_tensor=init_v,
    result=out_v,
    ordered=True,
    parallel=False,
  )
  sfn = ssa.Function(
    name="ssa_bad", params=[n_s, src_v], results=[out_v], body=[ssa.LiteralTensor(init_v, zero=True), s_sc_stmt]
  )
  sb = abstract_interpret_ssa(sfn)
  s_sc_stmt.parallel = True
  sa = abstract_interpret_ssa(sfn)
  with pytest.raises(InternalError, match="SSA ordering/parallelism violation"):
    check_ssa_contract(SSA_PASS_CONTRACTS["ssa_algebraic_simplify"], sb, sa, sfn)


# ---------------------------------------------------------------------------
# 4. Zero runtime / compile-time overhead when verify_contracts is disabled
# ---------------------------------------------------------------------------


@par.jit
def _zero_cost_probe(x):
  return np.sum(x * x + np.float32(1.0))


def test_zero_overhead_when_verify_contracts_disabled(monkeypatch):
  """When verify_contracts is False (the default), abstract_interpret_ir/ssa are never invoked."""
  monkeypatch.delenv("PARAKEET_VERIFY_CONTRACTS", raising=False)
  monkeypatch.setattr(par.config, "verify_contracts", False)
  called = [0]

  def _boom(*_args, **_kwargs):
    called[0] += 1
    raise AssertionError("abstract_interpret should not run when verify_contracts is False")

  monkeypatch.setattr(contracts, "abstract_interpret_ir", _boom)
  monkeypatch.setattr(contracts, "abstract_interpret_ssa", _boom)
  x = np.arange(32, dtype=np.float32)
  with par.options(backend="c", verify_contracts=False):
    par.api._tables.pop(_zero_cost_probe.fn.__code__, None)
    got = float(_zero_cost_probe(x))
  assert called[0] == 0
  np.testing.assert_allclose(got, float(np.sum(x * x + 1.0)), rtol=1e-5)


# ---------------------------------------------------------------------------
# 5. End-to-end contract + pass-toggle differential verification across passes
# ---------------------------------------------------------------------------


@par.jit
def _multi_pass_workload(x, w, idx):
  # Exercises Map, Reduce (matmul + softmax), Recur (cumsum), Expand/filter, and Scatter!
  h = np.tanh(x @ w)
  mx = np.max(h, axis=1, keepdims=True)
  ex = np.exp(h - mx)
  sm = ex / np.sum(ex, axis=1, keepdims=True)
  cs = np.cumsum(sm, axis=1)
  n = x.shape[0]
  bins = np.zeros(8, dtype=np.float32)
  for i in range(n):
    b = idx[i]
    bins[b] += cs[i, -1]
  pos = cs[cs > np.float32(0.5)]
  return bins, np.sum(pos)


def test_all_passes_contract_and_pass_toggle_differential():
  """Run multi-pass workload under verify_contracts=True AND toggle individual passes off vs full pipeline."""
  rng = np.random.default_rng(42)
  x = rng.normal(0.0, 0.5, size=(24, 16)).astype(np.float32)
  w = rng.normal(0.0, 0.5, size=(16, 12)).astype(np.float32)
  idx = rng.integers(0, 8, size=24, dtype=np.int64)

  with par.options(backend="multicore", num_threads=2, verify_contracts=True):
    ref_bins, ref_sum = _multi_pass_workload(x, w, idx)
    ref_bins = np.asarray(ref_bins)
    ref_sum = float(ref_sum)

  # Toggle key passes individually off and confirm exact numerical parity + zero contract violations
  for skip_pass in (
    "ssa ir",
    "normalize",
    "vertical fusion",
    "filter fusion",
    "sibling fusion",
    "monoidal tiling",
    "chunkwise scan",
    "tiling",
  ):
    with par.options(backend="multicore", num_threads=2, verify_contracts=True, skip_transforms=(skip_pass,)):
      got_bins, got_sum = _multi_pass_workload(x, w, idx)
      np.testing.assert_allclose(np.asarray(got_bins), ref_bins, rtol=1e-4, atol=1e-5, err_msg=f"skip={skip_pass}")
      np.testing.assert_allclose(float(got_sum), ref_sum, rtol=1e-4, atol=1e-5, err_msg=f"skip={skip_pass}")


# ---------------------------------------------------------------------------
# 6. Real compiler bugs caught by the all-pass contract sweep
# ---------------------------------------------------------------------------


@par.jit
def _coupled_scatter_unused_carry_field(idx, x, y):
  # Second output channel is unused after scatter_reduce, yet its initial value (10.0)
  # is read inside the coupled combiner to compute the live first output channel!
  o0, _ = par.scatter_reduce(
    3,
    idx,
    (x, y),
    init=(0.0, 10.0),
    op=lambda a, b: (a[0] + a[1] * b[0], a[1] + b[1]),
  )
  return o0


def test_dead_code_preserves_coupled_scatter_carry_init_and_drops_fully_dead_scatter():
  """Regression test for real silent-data-corruption bug caught by PARAKEET_VERIFY_CONTRACTS=1:
  ``simplify.buffer_liveness`` previously dropped the initialization of unused coupled
  ``IndexScatter`` carry buffers while the surviving scatter still read them."""
  idx = np.array([0, 1, 0, 2, 1], dtype=np.int64)
  x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
  y = np.array([0.5, 1.5, 2.5, 3.5, 4.5], dtype=np.float64)
  ref = np.zeros(3, dtype=np.float64)
  st1 = np.full(3, 10.0, dtype=np.float64)
  for k in range(len(idx)):
    b = int(idx[k])
    ref[b] = ref[b] + st1[b] * x[k]
    st1[b] = st1[b] + y[k]

  with par.options(backend="c", verify_contracts=True):
    got = np.asarray(_coupled_scatter_unused_carry_field(idx, x, y))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

  # Pure fully-dead IndexScatter (all update channels unused, no checks/effects in body)
  # must still be eliminated by dead_code along with its temp allocation.
  from parakeet.transforms.simplify import dead_code

  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  src = ir.Var("src", BufType(Float32))
  dead_buf = ir.Var("dead_buf", BufType(Float32))
  i = ir.Var("i", Int64)
  s_sc = ir.Scope("sc", sc)
  sc.owned.append(dead_buf)
  sct = ir.IndexScatter(
    (n,), (i,), [ir.ReleaseScope(s_sc)], n, i, [ir.ScatterUpdate(dead_buf, ir.Load(src, i), "add")], s_sc
  )
  fn_dead = ir.Function(
    name="drop_dead_scatter",
    params=[ir.ArrayParam(src, ir.Var("off", Int64), (n,), None, writes=False)],
    results=[ops.ZERO],
    body=[ir.Alloc(dead_buf, n, zero=True), sct, ir.ReleaseScope(sc)],
    scope=sc,
  )
  before = abstract_interpret_ir(fn_dead)
  dead_code(fn_dead, None)
  after = abstract_interpret_ir(fn_dead)
  check_ir_contract(IR_PASS_CONTRACTS["dead code"], before, after, fn_dead)
  assert not any(isinstance(st, (ir.IndexScatter, ir.Alloc)) for st in ir.walk_stmts(fn_dead.body))


def test_unravel_zero_emits_no_division_and_signed_interval_mul_quadrants():
  """Regression test for ``Loops.unravel(ZERO, shape)`` emitting unguarded ``0 // shape[k]``
  and 4-quadrant exact one-sided ``SignedInterval.mul``."""
  from parakeet.transforms.contracts import SignedInterval
  from parakeet.transforms.lowering import Loops

  m, n = ir.Var("M", Int64), ir.Var("N", Int64)
  blk: list[ir.Stmt] = []
  lp = Loops(blk, {}, ir.Scope("fn"))
  coords = lp.unravel(ops.ZERO, (m, n))
  assert len(coords) == 2 and all(isinstance(c, ir.Const) and c.value == 0 for c in coords)
  assert blk == [], f"Expected zero emitted statements for unravel(0, (M, N)), got: {blk}"

  # Exact 4-quadrant SignedInterval.mul: -2 * [0, +inf) == (-inf, 0]
  neg2 = SignedInterval(-2, -2)
  nonneg = SignedInterval(0, None)
  nonpos = SignedInterval(None, 0)
  assert neg2.mul(nonneg) == SignedInterval(None, 0)
  assert nonneg.mul(neg2) == SignedInterval(None, 0)
  assert neg2.mul(nonpos) == SignedInterval(0, None)


# ---------------------------------------------------------------------------
# 7. Issue #708: side-effecting par.imap must materialize eagerly under fusion=True
# ---------------------------------------------------------------------------


@par.jit
def _imap_discarded_side_effect(x):
  out = np.zeros_like(x)

  def _cell(i):
    out[i] = x[i] * np.float32(2.0) + np.float32(1.0)
    return out[i]

  par.imap(_cell, x.shape[0])  # return value discarded (#708)
  return out


@par.jit
def _imap_side_effect_double_consumed(x):
  out = np.zeros_like(x)

  def _cell(i):
    out[i] = out[i] + x[i]
    return x[i]

  y = par.imap(_cell, x.shape[0])
  # Consuming y twice must NOT execute the in-place write to out twice!
  return out, y + y


def test_imap_external_side_effects_preserved_under_fusion():
  """Regression test for #708: side-effecting par.imap must not silently drop writes when
  its return value is unused under fusion=True, nor duplicate writes when consumed twice."""
  x = np.array([1.5, -2.0, 3.25, 4.0, -0.5, 6.0], dtype=np.float32)
  want_discard = x * np.float32(2.0) + np.float32(1.0)

  for fusion in (False, True):
    with par.options(backend="multicore", num_threads=2, fusion=fusion, verify_contracts=True):
      got_d = np.asarray(_imap_discarded_side_effect(x))
      np.testing.assert_allclose(got_d, want_discard, rtol=1e-6, atol=1e-6)
      got_out, got_yy = _imap_side_effect_double_consumed(x)
      np.testing.assert_allclose(np.asarray(got_out), x, rtol=1e-6, atol=1e-6)
      np.testing.assert_allclose(np.asarray(got_yy), x * np.float32(2.0), rtol=1e-6, atol=1e-6)


def test_dynamic_index_tile_ntiles_guarded_against_zero_tile_size():
  """Regression test for real divide-by-zero bug caught by CI-wide PARAKEET_VERIFY_CONTRACTS=1:
  ``IndexTile`` with a dynamic ``tile_shape`` expression (e.g. ``(1, N)``) must guard ``ntiles``
  against ``tile_size == 0`` rather than emitting an unguarded ``((N + N) - 1) // N``."""
  from parakeet.target import TargetProfile
  from parakeet.transforms import lowering

  sc = ir.Scope("fn")
  n = ir.Var("n", Int64)
  b = ir.Var("b", Int64)
  t_sc = ir.Scope("tile", sc)
  tile = ir.IndexTile(
    shape=(n,),
    tile_shape=(b,),
    origin=(ir.Var("o", Int64),),
    extent=(ir.Var("e", Int64),),
    stages=[],
    body=[ir.ReleaseScope(t_sc)],
    scope=t_sc,
    parallel=False,
  )
  fn = ir.Function("dyn_tile", [n, b], [tile, ir.ReleaseScope(sc)], [ops.ZERO], sc)
  pre = abstract_interpret_ir(fn)
  lowering.lower(fn, TargetProfile(kind="cpu"))
  post = abstract_interpret_ir(fn)
  check_ir_contract(ALL_PASS_CONTRACTS["lowering"], pre, post, fn)
  assert post.unguarded_zero_divisors == frozenset()


def test_abstract_interpret_ir_handles_cyclic_loop_bool_condition():
  """Regression test: ``_narrow_cond`` must terminate when a loop-carried boolean variable
  has a self-referential definition (e.g. ``cont = cont and (i < n)``)."""
  sc = ir.Scope("fn")
  w_sc = ir.Scope("w", sc)
  n = ir.Var("n", Int64)
  i = ir.Var("i", Int64)
  cont = ir.Var("cont", Bool)
  body = [
    ir.Assign(cont, ir.Const(True, Bool)),
    ir.Assign(i, ops.ZERO),
    ir.While(
      [
        ir.Assign(cont, ir.Prim("and", (cont, ir.Prim("lt", (i, n), Bool)), Bool)),
        ir.If(cont, [ir.Assign(i, ir.Prim("add", (i, ops.ONE), Int64))], [ir.Break()]),
        ir.ReleaseScope(w_sc),
      ],
      w_sc,
    ),
    ir.ReleaseScope(sc),
  ]
  fn = ir.Function("cyclic_bool", [n], body, [i], sc)
  summary = abstract_interpret_ir(fn)
  assert summary.unguarded_zero_divs == 0
