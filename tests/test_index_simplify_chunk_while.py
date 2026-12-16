"""Tests for chunked-while inductive divmod simplification in index_simplify."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
from parakeet.ndtypes import Int64
from parakeet.syntax import ir
from parakeet.syntax.ops import ONE, ZERO, iadd, imul, isub
from parakeet.transforms.index_simplify import simplify_lowered_indices


def test_chunk_while_eliminates_inner_floordiv_in_3d_gemm_bias_epilogue():
  """A 3-D broadcast GEMM + bias + activation epilogue must cancel
  ``floordiv(row * W + j, W)`` inside the chunked inner loop so the SIMD
  activation loop executes with zero integer division."""

  @par.jit(backend="multicore")
  def mlp_block(x, w1, b1, w2):
    h = np.tanh(x @ w1 + b1)
    return h @ w2

  rng = np.random.default_rng(42)
  x = rng.standard_normal((4, 17, 32)).astype(np.float32)
  w1 = rng.standard_normal((32, 64)).astype(np.float32)
  b1 = rng.standard_normal((64,)).astype(np.float32)
  w2 = rng.standard_normal((64, 32)).astype(np.float32)

  out = mlp_block(x, w1, b1, w2)
  ref = np.tanh(x @ w1 + b1) @ w2
  np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)

  spec = mlp_block.specialize(x, w1, b1, w2)
  src = spec.source
  # Find the body containing parakeet_simd_tanhf and verify its innermost for-loop has zero floordiv.
  in_fn = False
  fn_lines: list[str] = []
  tanh_bodies = 0
  for line in src.splitlines():
    if line.startswith("static void parakeet_body_"):
      in_fn = True
      fn_lines = [line]
    elif in_fn:
      fn_lines.append(line)
      if line == "}":
        txt = "\n".join(fn_lines)
        if "parakeet_simd_tanhf" in txt:
          tanh_bodies += 1
          # Inside the inner `for (` (indented 4+ spaces inside while or 2+ inside collapsed for),
          # there must be zero parakeet_floordiv_int64 calls.
          in_for = False
          for fl in fn_lines:
            if "for (" in fl and "for (;;)" not in fl:
              in_for = True
            elif in_for and fl.strip() == "}":
              in_for = False
            elif in_for:
              assert "parakeet_floordiv_int64" not in fl, f"Unexpected floordiv in SIMD tanh loop:\n{txt}"
        in_fn = False
  assert tanh_bodies >= 1


def test_chunk_while_eliminates_inner_floordiv_in_3d_embedding_gather():
  """3-D chunked loops (embedding gather + positional add) must cancel
  ``floordiv(row * C + j, C)`` inside the inner loop."""

  @par.jit(backend="multicore")
  def embed_add(tok_w, pos_w, tokens):
    return tok_w[tokens] + pos_w

  rng = np.random.default_rng(7)
  tok_w = rng.standard_normal((32, 24)).astype(np.float32)
  pos_w = rng.standard_normal((13, 24)).astype(np.float32)
  tokens = rng.integers(0, 32, size=(5, 13), dtype=np.int32)

  out = embed_add(tok_w, pos_w, tokens)
  np.testing.assert_allclose(out, tok_w[tokens] + pos_w, rtol=1e-6, atol=1e-6)

  spec = embed_add.specialize(tok_w, pos_w, tokens)
  src = spec.source
  in_for = False
  for line in src.splitlines():
    if "for (" in line and "for (;;)" not in line:
      in_for = True
    elif in_for and line.strip() == "}":
      in_for = False
    elif in_for:
      assert "parakeet_floordiv_int64" not in line, f"Unexpected floordiv in inner gather loop: {line}"


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (16, 65), (5, 13)])
def test_chunk_while_non_multiple_and_edge_shapes(shape):
  """Verify exact results across prime, singleton, and non-multiple shapes."""

  @par.jit(backend="multicore")
  def f(x, w, b):
    return np.tanh(x @ w + b) + x[:, :1]

  m, k = shape
  n = k + 5
  rng = np.random.default_rng(m * 100 + k)
  x = rng.standard_normal((m, k)).astype(np.float32)
  w = rng.standard_normal((k, n)).astype(np.float32)
  b = rng.standard_normal((n,)).astype(np.float32)
  np.testing.assert_allclose(f(x, w, b), np.tanh(x @ w + b) + x[:, :1], rtol=1e-4, atol=1e-4)


def test_chunk_while_invariant_rejects_mutated_flat_in_body():
  """Soundness guard: if the inner body mutates ``flat`` or ``W``, the chunk-while
  invariant must NOT assume ``0 <= flat < stop`` and must preserve the floordiv."""
  w_v = ir.Var("W", Int64)
  total_v = ir.Var("total", Int64)
  nchunks_v = ir.Var("nchunks", Int64)
  chunk_v = ir.Var("chunk", Int64)
  start_v = ir.Var("start", Int64)
  stop_v = ir.Var("stop", Int64)
  flat_v = ir.Var("flat", Int64)
  row_v = ir.Var("row", Int64)
  j0_v = ir.Var("j0", Int64)
  j1_v = ir.Var("j1", Int64)
  j_v = ir.Var("j", Int64)
  q_inner = ir.Var("q_inner", Int64)
  out_buf = ir.Var("out", ir.BufType(Int64))
  in_buf = ir.Var("inp", ir.BufType(Int64))
  in_off = ir.Var("in_off", Int64)
  in_n0 = ir.Var("in_n0", Int64)

  loop_scope = ir.Scope("loop")
  while_scope = ir.Scope("loop")
  par_scope = ir.Scope("par")
  fn_scope = ir.Scope("function")

  # Malicious body mutates flat_v inside the inner ForRange.
  inner_for = ir.ForRange(
    j_v,
    j0_v,
    j1_v,
    ONE,
    [
      ir.Assign(flat_v, ir.Const(-5, Int64)),
      ir.Assign(q_inner, ir.Prim("floordiv", (iadd(imul(row_v, w_v), j_v), w_v), Int64)),
      ir.Store(out_buf, j_v, q_inner),
    ],
    loop_scope,
  )
  wstmt = ir.While(
    [
      ir.If(ir.Prim("ge", (flat_v, stop_v), ir.Bool), [ir.Break()], []),
      ir.Assign(row_v, ir.Prim("floordiv", (flat_v, w_v), Int64)),
      ir.Assign(j0_v, isub(flat_v, imul(row_v, w_v))),
      ir.Assign(j1_v, ir.Prim("min", (w_v, isub(stop_v, imul(row_v, w_v))), Int64)),
      inner_for,
      ir.Assign(flat_v, iadd(j1_v, imul(row_v, w_v))),
    ],
    while_scope,
  )
  pl = ir.ParLoop(
    total=total_v,
    nchunks=nchunks_v,
    chunk=chunk_v,
    start=start_v,
    stop=stop_v,
    body=[ir.Assign(flat_v, start_v), wstmt],
    scope=par_scope,
  )
  fn = ir.Function(
    name="bad_chunk_mut",
    params=[ir.ArrayParam(in_buf, in_off, (in_n0, w_v), None)],
    body=[
      ir.Assign(total_v, imul(in_n0, w_v)),
      ir.Alloc(out_buf, w_v),
      pl,
    ],
    results=[ir.ArrayResult(out_buf, ZERO, (w_v,), (ONE,), Int64)],
    scope=fn_scope,
  )
  simplify_lowered_indices(fn)
  # The inner floordiv must NOT be simplified away because flat_v was mutated.
  has_inner_div = any(
    isinstance(s, ir.Assign) and s.var is q_inner and isinstance(s.value, ir.Prim) and s.value.op == "floordiv"
    for s in ir.walk_stmts(inner_for.body)
  )
  assert has_inner_div
