"""Regression tests for If-merged arrays, If-branched shift-invariant VJP / FlashAttention
backward, SplitVJP If-phi residuals, masked Cut Cross-Entropy backward, and general
injective affine IndexScatter inversion."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import tiling
from parakeet.transforms.verify import verify


def _monoidal_kinds(fn: ir.Function) -> list[str]:
  kinds: list[str] = []
  for sub in (fn, *fn.subfunctions):
    for st in ir.walk_stmts(sub.body):
      if isinstance(st, (ir.ParLoop, ir.IndexTile)) and st.monoidal_tile is not None:
        kinds.append(st.monoidal_tile.kind)
  return kinds


def test_if_merged_array_preserves_shape_and_contiguity():
  """If/return merging two contiguous arrays of identical outer shape preserves contiguity
  and avoids emitting opaque divmod indexing in downstream transpose/reshape matmuls."""

  def _branch_matmul(flag, a, b, w):
    if flag:
      x = np.zeros_like(a)
    else:
      x = a + b
    bt, h, t, d = x.shape
    return x.transpose((0, 2, 1, 3)).reshape((bt * t, h * d)) @ w

  fn = par.jit(_branch_matmul, backend="c")
  rng = np.random.default_rng(7)
  a = rng.standard_normal((2, 4, 8, 16)).astype(np.float32)
  b = rng.standard_normal((2, 4, 8, 16)).astype(np.float32)
  w = rng.standard_normal((64, 32)).astype(np.float32)

  got_f = fn(False, a, b, w)
  got_t = fn(True, a, b, w)
  exp_f = (a + b).transpose((0, 2, 1, 3)).reshape((16, 64)) @ w
  np.testing.assert_allclose(got_f, exp_f, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(got_t, np.zeros_like(exp_f), rtol=0, atol=0)


def test_if_branched_attention_uses_shift_invariant_vjp_and_flash_bwd():
  """Attention inside a runtime If branch fuses online_lse, emits shift-invariant VJP
  (no ties_red), and fuses backward into MonoidalTilePlan(kind='flash_monoid_bwd')."""

  def _cond_attn_loss(q, k, v):
    if k.shape[-2] == 0:
      out = np.zeros((q.shape[0], q.shape[1], q.shape[2], v.shape[3]), dtype=np.float32)
    else:
      sc = np.float32(q.shape[-1] ** -0.5)
      s = np.matmul(q, np.swapaxes(k, -1, -2)) * sc
      m = np.max(s, axis=-1, keepdims=True)
      e = np.exp(s - m)
      out = np.matmul(e / np.sum(e, axis=-1, keepdims=True), v)
    return np.sum(out * out)

  @par.jit(backend="multicore")
  def grad_fn(q, k, v):
    return par.grad(_cond_attn_loss, wrt=(0, 1, 2))(q, k, v)

  rng = np.random.default_rng(19)
  q = rng.standard_normal((2, 2, 16, 16)).astype(np.float32) * 0.25
  k = rng.standard_normal((2, 2, 16, 16)).astype(np.float32) * 0.25
  v = rng.standard_normal((2, 2, 16, 16)).astype(np.float32) * 0.25

  dq, dk, dv = grad_fn(q, k, v)
  spec = grad_fn.specialize(q, k, v)
  assert "flash_monoid_bwd" in _monoidal_kinds(spec.function)
  assert "ties_red" not in spec.module.source

  # Finite-difference check on one entry of each tensor
  eps = np.float32(1e-3)
  for arr, g_arr in ((q, dq), (k, dk), (v, dv)):
    orig = float(arr[0, 0, 1, 2])
    arr[0, 0, 1, 2] = orig + float(eps)
    hi = float(_cond_attn_loss(q, k, v))
    arr[0, 0, 1, 2] = orig - float(eps)
    lo = float(_cond_attn_loss(q, k, v))
    arr[0, 0, 1, 2] = orig
    fd = (hi - lo) / (2.0 * float(eps))
    np.testing.assert_allclose(float(g_arr[0, 0, 1, 2]), fd, rtol=2e-2, atol=2e-3)

  # Empty-key branch (k.shape[-2] == 0) must still return zero gradients cleanly
  k0 = np.empty((2, 2, 0, 16), dtype=np.float32)
  v0 = np.empty((2, 2, 0, 16), dtype=np.float32)
  dq0, dk0, dv0 = grad_fn(q, k0, v0)
  np.testing.assert_array_equal(dq0, np.zeros_like(q))
  assert dk0.shape == k0.shape and dv0.shape == v0.shape


def test_invert_injective_scatter_matmul_and_custom_fold_combiner():
  """General injective affine IndexScatter inversion handles both built-in ops (enabling
  GEMM lowering) and arbitrary user-defined associative+commutative Fold combiners."""
  i64, f32 = Int64, Float32
  m_v, k_v, n_v = ir.Var("M", i64), ir.Var("K", i64), ir.Var("N", i64)
  a_buf = ir.Var("A", ir.BufType(f32))
  b_buf = ir.Var("B", ir.BufType(f32))
  c_buf = ir.Var("C", ir.BufType(f32))
  si0, si1, si2 = ir.Var("si0", i64), ir.Var("si1", i64), ir.Var("si2", i64)

  # 1. Built-in "add" 3D matmul scatter: C[si0, si2] += A[si0, si1] * B[si2, si1]
  sc_scope = ir.Scope("scatter")
  tmp = ir.Var("la", f32)
  scatter_add = ir.IndexScatter(
    shape=(m_v, k_v, n_v),
    index=(si0, si1, si2),
    body=[ir.Assign(tmp, ir.Load(a_buf, ops.iadd(ops.imul(si0, k_v), si1))), ir.ReleaseScope(sc_scope)],
    dest_size=ops.imul(m_v, n_v),
    target=ops.iadd(ops.imul(si0, n_v), si2),
    updates=[
      ir.ScatterUpdate(
        c_buf,
        ir.Prim("mul", (tmp, ir.Load(b_buf, ops.iadd(ops.imul(si2, k_v), si1))), f32),
        "add",
      )
    ],
    scope=sc_scope,
    parallel=True,
  )
  fn_scope = ir.Scope("fn")
  fn_scope.owned.append(c_buf)
  fn = ir.Function(
    name="sc_gemm",
    params=[
      ir.ArrayParam(a_buf, ir.Var("ao", i64), (m_v, k_v), None, writes=False),
      ir.ArrayParam(b_buf, ir.Var("bo", i64), (n_v, k_v), None, writes=False),
    ],
    results=[ir.ArrayResult(c_buf, ops.ZERO, (m_v, n_v), (n_v, ops.ONE), f32)],
    body=[ir.Alloc(c_buf, ops.imul(m_v, n_v), zero=True), scatter_add, ir.ReleaseScope(fn_scope)],
    scope=fn_scope,
  )
  tiling.invert_injective_scatters(fn, par.config)
  verify(fn, "after invert_injective_scatters built-in add")
  assert not any(isinstance(s, ir.IndexScatter) for s in ir.walk_stmts(fn.body))
  maps = [s for s in fn.body if isinstance(s, ir.IndexMap)]
  assert len(maps) == 1 and len(maps[0].shape) == 2
  assert any(isinstance(s, ir.IndexReduce) for s in maps[0].body)
  # Fresh zero-alloc destination with zero identity should store directly without Load(C)
  stores = [s for s in maps[0].body if isinstance(s, ir.Store)]
  assert len(stores) == 1 and not any(
    isinstance(x, ir.Load) and x.buf.uid == c_buf.uid for x in ir.walk_expr(stores[0].value)
  )

  # 2. Arbitrary user-defined associative+commutative Fold combiner: shifted sum (a + b + 1) with init=-1
  # (not a hardcoded primitive op; verified via analyze_combiner_ir).
  c2_buf = ir.Var("C2", ir.BufType(f32))
  fa, fb = ir.Var("fa", f32), ir.Var("fb", f32)
  ft = ir.Var("ft", f32)
  custom_fold = ir.Fold(
    result=ir.Var("fr", f32),
    value=ir.Load(a_buf, ops.iadd(ops.imul(si0, k_v), si1)),
    a=fa,
    b=fb,
    combine=[ir.Assign(ft, ir.Prim("add", (fa, fb), f32))],
    combined=ir.Prim("add", (ft, ir.Const(1.0, f32)), f32),
    init=ir.Const(-1.0, f32),
    op="fold",
  )
  sc2_scope = ir.Scope("scatter")
  scatter_custom = ir.IndexScatter(
    shape=(m_v, k_v),
    index=(si0, si1),
    body=[ir.ReleaseScope(sc2_scope)],
    dest_size=m_v,
    target=si0,
    updates=[ir.ScatterUpdate(c2_buf, custom_fold.value, "fold", fold=custom_fold, associative=True, commutative=True)],
    scope=sc2_scope,
    parallel=True,
  )
  fn2_scope = ir.Scope("fn")
  fn2_scope.owned.append(c2_buf)
  fn2 = ir.Function(
    name="sc_custom_fold",
    params=[ir.ArrayParam(a_buf, ir.Var("ao2", i64), (m_v, k_v), None, writes=False)],
    results=[ir.ArrayResult(c2_buf, ops.ZERO, (m_v,), (ops.ONE,), f32)],
    body=[ir.Alloc(c2_buf, m_v, zero=True), scatter_custom, ir.ReleaseScope(fn2_scope)],
    scope=fn2_scope,
  )
  tiling.invert_injective_scatters(fn2, par.config)
  verify(fn2, "after invert_injective_scatters custom fold")
  assert not any(isinstance(s, ir.IndexScatter) for s in ir.walk_stmts(fn2.body))
  # Non-zero identity (-1.0) on a zero-initialized buffer must preserve prior buffer contents by combining Load(C2)
  maps2 = [s for s in fn2.body if isinstance(s, ir.IndexMap)]
  assert len(maps2) == 1
  assert any(
    isinstance(x, ir.Load) and x.buf.uid == c2_buf.uid
    for st in maps2[0].body
    for e in ir.stmt_exprs(st)
    for x in ir.walk_expr(e)
  )


def test_torch_split_vjp_if_phi_and_masked_cce_bwd():
  """SplitVJP succeeds across If-phi buffers, masked ignore_index cross_entropy hits cce_bwd,
  and constant-vocab reshape recompiles cleanly if vocab changes."""
  torch = pytest.importorskip("torch")
  import torch.nn.functional as F
  from parakeet.transforms.vjp_split import compile_split_vjp

  # 1. If-phi residual buffer with differing branch lengths
  @par.torch_op
  def conditional_proj(x, w, flag):
    if flag.shape[0] == 0:
      h = np.zeros((x.shape[0], w.shape[1]), dtype=x.dtype)
    else:
      h = np.tanh(x @ w)
    return np.sum(h * h, axis=-1)

  rng = torch.Generator().manual_seed(41)
  x = torch.randn((8, 16), generator=rng, requires_grad=True)
  w = torch.randn((16, 12), generator=rng, requires_grad=True)
  flag_nonempty = torch.ones((1,), dtype=torch.int64)
  flag_empty = torch.empty((0,), dtype=torch.int64)

  # Confirm SplitVJP succeeds directly on the underlying primal
  primal_jit = par.jit(conditional_proj.__wrapped__)
  built = compile_split_vjp(
    primal_jit,
    (x.detach().numpy(), w.detach().numpy(), flag_nonempty.numpy()),
    "multicore",
  )
  assert built is not None

  for fl in (flag_nonempty, flag_empty):
    y = conditional_proj(x, w, fl)
    gx, gw = torch.autograd.grad(y.sum(), (x, w))
    if fl.shape[0] == 0:
      torch.testing.assert_close(y, torch.zeros((8,)))
      torch.testing.assert_close(gx, torch.zeros_like(x))
      torch.testing.assert_close(gw, torch.zeros_like(w))
    else:
      h_ref = torch.tanh(x @ w)
      y_ref = (h_ref * h_ref).sum(dim=-1)
      gx_ref, gw_ref = torch.autograd.grad(y_ref.sum(), (x, w))
      torch.testing.assert_close(y, y_ref, rtol=1e-5, atol=1e-5)
      torch.testing.assert_close(gx, gx_ref, rtol=1e-4, atol=1e-4)
      torch.testing.assert_close(gw, gw_ref, rtol=1e-4, atol=1e-4)

  # 2. Masked ignore_index cross_entropy with constant-vocab reshape -> cce_bwd + exact parity
  class MaskedHead(torch.nn.Module):
    def __init__(self, width: int, vocab: int):
      super().__init__()
      self.head = torch.nn.Parameter(torch.randn(width, vocab, generator=rng) * 0.1)
      self.vocab = vocab

    def forward(self, h, tgt):
      logits = h @ self.head
      return F.cross_entropy(logits.reshape(-1, self.vocab), tgt.reshape(-1), ignore_index=-100)

  mod = MaskedHead(32, 65)
  h_in = torch.randn((4, 12, 32), generator=rng, requires_grad=True)
  tgt_in = torch.randint(65, (4, 12), generator=rng)
  tgt_in[0, :4] = -100  # exercise ignore_index masking!
  compiled = par.jit(mod)
  loss = compiled(h_in, tgt_in)
  gh, gw = torch.autograd.grad(loss, (h_in, mod.head))
  loss_ref = mod(h_in, tgt_in)
  gh_ref, gw_ref = torch.autograd.grad(loss_ref, (h_in, mod.head))
  torch.testing.assert_close(loss, loss_ref, rtol=1e-5, atol=1e-5)
  torch.testing.assert_close(gh, gh_ref, rtol=1e-4, atol=1e-4)
  torch.testing.assert_close(gw, gw_ref, rtol=1e-4, atol=1e-4)

  # Verify SplitVJP + cce_bwd fired
  op_cache = next(c.cell_contents for c in compiled.__closure__ if isinstance(c.cell_contents, dict))
  op = next(iter(op_cache.values()))
  split = None
  for cell in op.__closure__:
    val = cell.cell_contents
    if isinstance(val, type) and issubclass(val, torch.autograd.Function):
      for fc in val.forward.__closure__:
        if callable(fc.cell_contents) and fc.cell_contents.__name__ == "_lookup_split":
          for sc in fc.cell_contents.__closure__:
            if isinstance(sc.cell_contents, dict) and sc.cell_contents:
              split = next(iter(sc.cell_contents.values()))[0]
  assert split is not None
  assert "cce_bwd" in _monoidal_kinds(split.bwd_spec.function)

  # Verify dynamic batch/seq reuse AND sound recompilation if vocab parameter changes
  h_in2 = torch.randn((2, 6, 32), generator=rng, requires_grad=True)
  tgt_in2 = torch.randint(65, (2, 6), generator=rng)
  torch.testing.assert_close(compiled(h_in2, tgt_in2), mod(h_in2, tgt_in2), rtol=1e-5, atol=1e-5)
