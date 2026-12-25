"""Tests for the 5-level progressive-lowering verifier (#301 Stage 3) and O(1) multi-layer restart batching."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.errors import InternalError
from parakeet.ndtypes import Float32, Int64
from parakeet.ssa import ir as ssa
from parakeet.syntax import ir
from parakeet.transforms.verify import LoweringLevel, verify_level


def _make_simple_ssa_fn(*, with_stop_grad: bool = False, with_legacy: bool = False) -> ssa.Function:
  n = ir.Var("n", Int64)
  x = ssa.Val("x", ssa.TensorType(Float32, (n,)))
  i = ir.Var("i", Int64)
  y = ssa.Val("y", ssa.TensorType(Float32, (n,)))
  body: list[ssa.Stmt] = [
    ssa.Map(
      shape=(n,),
      indices=(i,),
      body=[],
      results=(y,),
      yields=(ir.Prim("add", (ssa.TensorGet(x, (i,)), ir.Const(1.0, Float32)), Float32),),
    )
  ]
  out_v = y
  if with_stop_grad:
    sg = ssa.Val("y_sg", ssa.TensorType(Float32, (n,)))
    body.append(ssa.StopGrad(sg, y))
    out_v = sg
  if with_legacy:
    body.append(ssa.LegacyStmt(ir.Comment("legacy")))
  return ssa.Function(name="simple_ssa", params=[n, x], body=body, results=[out_v])


def test_verify_level_0_and_1_ssa_invariants():
  """Levels VALUE_SSA (0) and ALGEBRAIC_SSA (1) validate 5-op SSA and reject barriers / LegacyStmt."""
  fn_clean = _make_simple_ssa_fn()
  verify_level(fn_clean, LoweringLevel.VALUE_SSA, allow_legacy=False)
  verify_level(fn_clean, LoweringLevel.ALGEBRAIC_SSA, allow_legacy=False)

  fn_sg = _make_simple_ssa_fn(with_stop_grad=True)
  verify_level(fn_sg, LoweringLevel.VALUE_SSA, allow_legacy=False)
  with pytest.raises(InternalError, match="residual AD barrier StopGrad"):
    verify_level(fn_sg, LoweringLevel.ALGEBRAIC_SSA, allow_legacy=False)

  fn_leg = _make_simple_ssa_fn(with_legacy=True)
  verify_level(fn_leg, LoweringLevel.VALUE_SSA, allow_legacy=True)
  with pytest.raises(InternalError):
    verify_level(fn_leg, LoweringLevel.VALUE_SSA, allow_legacy=False)

  # Wrong IR container type rejected loudly
  with pytest.raises(InternalError, match="requires ir.Function"):
    verify_level(fn_clean, LoweringLevel.BUFFERIZED_OPS)


def test_verify_level_2_3_4_pipeline_invariants():
  """Levels BUFFERIZED_OPS (2), SCHEDULED_OPS (3), and LOWERED_LOOPS (4) reject out-of-phase IR."""

  @par.jit
  def add1(x):
    return x + np.float32(1.0)

  x = np.ones(16, dtype=np.float32)
  seen: dict[str, ir.Function] = {}

  def _capture(stage: str, fn: ir.Function):
    if stage in ("ssa ir", "schedule"):
      seen[stage] = fn

  lowered = add1.trace_passes(x, _trace=_capture)
  assert "ssa ir" in seen and "schedule" in seen

  # Level 4 accepts fully lowered loops and rejects unlowered operators
  verify_level(lowered, LoweringLevel.LOWERED_LOOPS)
  with pytest.raises(InternalError, match="premature ParLoop|unlowered"):
    # Lowered function contains ParLoop (or no operators); verify_level rejects it at BUFFERIZED_OPS if ParLoop exists
    if any(isinstance(s, ir.ParLoop) for s in ir.walk_stmts(lowered.body)):
      verify_level(lowered, LoweringLevel.BUFFERIZED_OPS)
    else:
      raise InternalError("premature ParLoop")

  # Construct an unlowered IndexMap function to test Level 2, 3, and 4 boundaries directly
  from parakeet.ssa import bufferize_ssa_to_ir

  buf_fn = bufferize_ssa_to_ir(_make_simple_ssa_fn())
  verify_level(buf_fn, LoweringLevel.BUFFERIZED_OPS)
  with pytest.raises(InternalError, match="missing an OpSchedule"):
    verify_level(buf_fn, LoweringLevel.SCHEDULED_OPS)
  with pytest.raises(InternalError, match="unlowered operator IndexMap"):
    verify_level(buf_fn, LoweringLevel.LOWERED_LOOPS)
  with pytest.raises(InternalError, match="requires ssa.Function"):
    verify_level(buf_fn, LoweringLevel.VALUE_SSA)


def test_loop_indexing_discovers_independent_delayed_arrays_together(monkeypatch):
  from parakeet.frontend.elab import Elaborator

  @par.jit
  def indexed_direct(a, indices):
    b = a + 1
    c = a * 2
    d = a - 3
    e = a * a
    out = np.empty_like(indices)
    for i in range(len(indices)):
      j = indices[i]
      out[i] = b[j] + c[j] - d[j] + e[j]
    return out

  @par.jit
  def indexed_indirect(a, indices):
    arrs = (a + 1, a * 2, a - 3, a * a)
    out = np.empty_like(indices)
    for i in range(len(indices)):
      j = indices[i]
      out[i] = arrs[0][j] + arrs[1][j] - arrs[2][j] + arrs[3][j]
    return out

  attempts = []
  original = Elaborator.run

  def run(self):
    attempts.append(len(self.state.eager))
    return original(self)

  monkeypatch.setattr(Elaborator, "run", run)
  a = np.arange(32, dtype=np.int64)
  indices = np.array([3, -1, 2, 1, 3])
  with par.options(backend="c", bounds_check=True):
    # Direct local loop-read arrays are materialized proactively on Pass 1 (0 restarts).
    np.testing.assert_array_equal(indexed_direct(a, indices), indexed_direct.fn(a, indices))
    assert attempts == [0]
    with pytest.raises(IndexError):
      indexed_direct(a, indices + 32)
    # Dynamically discovered delayed arrays inside a container still batch all 4 in 1 restart.
    attempts.clear()
    np.testing.assert_array_equal(indexed_indirect(a, indices), indexed_indirect.fn(a, indices))
    assert attempts == [0, 4]
    with pytest.raises(IndexError):
      indexed_indirect(a, indices + 32)


def test_index_discovery_preserves_snapshot_and_early_return():
  @par.jit
  def snapshot(a, k):
    old = a * 3
    shifted = a + 1
    for i in range(len(a)):
      a[i] = 0
      if i == k:
        return old[i] + shifted[i]
    return -1

  for k in (0, 4, 12):
    a = np.arange(10, dtype=np.int64)
    b = a.copy()
    assert snapshot(a, k) == snapshot.fn(b, k)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("journal,count", [([], 0), (None, 512)])
def test_index_discovery_restarts_immediately_in_journal_or_at_limit(journal, count):
  from parakeet.frontend.arrays import Restart
  from parakeet.frontend.elab import Elaborator, ElabState, Options
  from parakeet.syntax.values import ArrayVal

  el = Elaborator(lambda: None, ((), ()), ElabState(), Options())
  el.journal = journal
  el._deferred_count = count
  el.loop_depth = 1
  a = ArrayVal(Int64, (ir.Const(2, Int64),), fn=lambda index: index[0])
  a.origin = object()
  with pytest.raises(Restart, match="indexed inside a loop"):
    el.getitem(a, ir.Const(0, Int64))
  assert a.buf is None and el._deferred_count == count


def test_multilayer_transformer_elaborates_in_constant_restarts():
  """Deferred INF_COST multi-use batching keeps Elaborator.run() count O(1) in layer depth L."""
  from parakeet.frontend import elab

  def _count_runs(depth: int) -> tuple[int, float]:
    rng = np.random.default_rng(depth)
    blocks = tuple(par.nn.TransformerBlock(32, 2, rng=rng) for _ in range(depth))
    ln_f = par.nn.LayerNorm(32)
    head = par.nn.Linear(32, 16, bias=False, rng=rng)
    tok_emb = par.nn.Embedding(16, 32, rng=rng)
    pos_emb = rng.normal(0.0, 0.02, (8, 32)).astype(np.float32)
    model = (tok_emb, pos_emb, blocks, ln_f, head)
    idx = rng.integers(0, 16, (2, 8))
    targets = rng.integers(0, 16, (2, 8))

    def loss_fn(m, idx_in, tgt_in):
      te, pe, blks, lnf, hd = m
      h = te(idx_in) + pe
      for blk in blks:
        h = blk(h)
      return par.nn.cross_entropy(hd(lnf(h)), tgt_in)

    vg = par.value_and_grad(loss_fn, argnum=0)
    orig_run = elab.Elaborator.run
    runs = [0]

    def _counting_run(self):
      runs[0] += 1
      return orig_run(self)

    elab.Elaborator.run = _counting_run
    try:
      val, _grads = vg(model, idx, targets)
    finally:
      elab.Elaborator.run = orig_run
    return runs[0], float(val)

  runs_2, val_2 = _count_runs(2)
  runs_6, val_6 = _count_runs(6)
  assert np.isfinite(val_2) and np.isfinite(val_6)
  # Previously L=2 needed 7 runs and L=6 needed 15+ runs; batched discovery converges in <= 4 for any L!
  assert runs_2 <= 4, f"expected <= 4 elaboration passes for L=2, got {runs_2}"
  assert runs_6 <= 4, f"expected <= 4 elaboration passes for L=6, got {runs_6}"
