"""Tests for Wave 5D (#251): Generalized chunkwise parallel scan tiling across
both ``ir.IndexScan`` and ``ir.ForRange`` driven by ``algebraic_properties``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

import parakeet as pk
from parakeet.ndtypes import BFloat16, BufType, Float32, Int64
from parakeet.syntax import ir, ops
from parakeet.transforms import pipeline, tile_scan
from parakeet.transforms.verify import verify


def _inspect_after_tile_scan(fn, args, probe, **opts):
  """Run ``probe(ir_fn)`` immediately after the ``chunkwise scan`` pass."""
  result: dict[str, object] = {}
  orig_run = pipeline.run

  def hooked(ir_fn, options, trace=None):
    def tr(name, f):
      if name == "chunkwise scan":
        result["val"] = probe(f)
        result["dump"] = ir.fmt_function(f)
      if trace is not None:
        trace(name, f)

    orig_run(ir_fn, options, trace=tr)

  pipeline.run = hooked
  try:
    with pk.options(**opts):
      fn.specialize(*args)
  finally:
    pipeline.run = orig_run
  return result["val"], result["dump"]


def _has_alloc_prefix(fn: ir.Function, *prefixes: str) -> bool:
  return any(
    isinstance(s, ir.Alloc) and any(s.var.name.startswith(p) for p in prefixes) for s in ir.walk_stmts(fn.body)
  )


def _has_parallel_chunk_scan(fn: ir.Function, *prefixes: str) -> bool:
  has_alloc = _has_alloc_prefix(fn, *prefixes)
  has_par_map = any(isinstance(s, ir.IndexMap) and s.parallel for s in ir.walk_stmts(fn.body))
  return has_alloc and has_par_map


# ---------------------------------------------------------------------------
# 1. ir.IndexScan (par.scan): Associative, Batched, and Recurrence-Lifted
# ---------------------------------------------------------------------------


@pk.jit
def _iscan_add(x):
  return pk.scan(pk.add, x)


@pk.jit
def _iscan_add_init(x, init):
  return pk.scan(pk.add, x, init=init)


@pk.jit
def _iscan_mul(x):
  return pk.scan(pk.multiply, x)


@pk.jit
def _iscan_max(x):
  return pk.scan(np.maximum, x)


@pk.jit
def _iscan_min(x):
  return pk.scan(np.minimum, x)


@pk.jit
def _iscan_logaddexp(x):
  return pk.scan(np.logaddexp, x)


@pk.jit
def _iscan_bitxor(x):
  return pk.scan(np.bitwise_xor, x)


@pk.jit
def _iscan_bitor(x):
  return pk.scan(np.bitwise_or, x)


@pk.jit
def _iscan_bitand(x):
  return pk.scan(np.bitwise_and, x)


@pk.jit
def _iscan_custom_poly(x):
  return pk.scan(lambda u, v: u + v + u * v, x)


@pk.jit
def _iscan_axis0(x):
  return pk.scan(pk.add, x, axis=0)


@pk.jit
def _iscan_axis1_max(x):
  return pk.scan(np.maximum, x, axis=1)


@pk.jit
def _iscan_affine_seeded(x, s0):
  return pk.scan(lambda acc, v: np.float32(0.92) * acc + v, x, init=s0)


@pk.jit
def _iscan_affine_unseeded(x):
  return pk.scan(lambda acc, v: np.float32(0.92) * acc + v, x)


@pk.jit
def _iscan_tropical_max_seeded(x, s0):
  return pk.scan(lambda acc, v: np.maximum(acc + np.float32(-0.35), v), x, init=s0)


@pk.jit
def _iscan_tropical_min_seeded(x, s0):
  return pk.scan(lambda acc, v: np.minimum(acc + np.float32(0.35), v), x, init=s0)


@pk.jit
def _iscan_structured_affine(a, b):
  def combine(l, r):
    return (r[0] * l[0], r[0] * l[1] + r[1])

  return pk.scan(combine, (a, b))


@pk.jit
def _iscan_structured_tropical(a, b):
  def combine(l, r):
    return (r[0] + l[0], np.maximum(r[0] + l[1], r[1]))

  return pk.scan(combine, (a, b))


def test_index_scan_associative_ir_and_accuracy():
  rng = np.random.default_rng(101)

  for dtype, rtol in ((np.float32, 1e-4), (np.float64, 1e-11)):
    for T in (213, 64, 17):
      x = rng.standard_normal(T).astype(dtype)
      if T == 213 and dtype is np.float32:
        # Standalone primitive 1D associative IndexScan stays native parallel IndexScan for lower_scan
        native_add, dump = _inspect_after_tile_scan(
          _iscan_add,
          (x,),
          lambda f: (
            not _has_alloc_prefix(f, "ts_")
            and any(isinstance(s, ir.IndexScan) and s.parallel and s.fold.op == "add" for s in ir.walk_stmts(f.body))
          ),
          blas=False,
          verify=True,
        )
        assert native_add, f"Expected native parallel IndexScan for standalone primitive add:\n{dump}"

        # Custom associative IndexScan (logaddexp) is tiled into chunked parallel scan + inter-chunk IndexScan
        tiled_lae, dump_lae = _inspect_after_tile_scan(
          _iscan_logaddexp,
          (x,),
          lambda f: (
            _has_parallel_chunk_scan(f, "ts_chS")
            and any(isinstance(s, ir.IndexScan) and s.parallel for s in ir.walk_stmts(f.body))
          ),
          blas=False,
          verify=True,
        )
        assert tiled_lae, f"Expected tiled logaddexp IndexScan with inter-chunk IndexScan:\n{dump_lae}"

      with pk.options(blas=False, verify=True):
        np.testing.assert_allclose(_iscan_add(x), np.cumsum(x), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(_iscan_add_init(x, dtype(2.5)), dtype(2.5) + np.cumsum(x), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(_iscan_max(x), np.maximum.accumulate(x), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(_iscan_min(x), np.minimum.accumulate(x), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(_iscan_logaddexp(x), np.logaddexp.accumulate(x), rtol=rtol, atol=rtol)

      pos = rng.uniform(0.95, 1.05, size=T).astype(dtype)
      with pk.options(blas=False, verify=True):
        np.testing.assert_allclose(_iscan_mul(pos), np.cumprod(pos), rtol=1e-3 if dtype is np.float32 else 1e-10)

  # Custom associative polynomial u + v + u * v
  small = rng.uniform(-0.02, 0.02, size=150).astype(np.float64)
  tiled_poly, dump_p = _inspect_after_tile_scan(
    _iscan_custom_poly, (small,), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert tiled_poly, f"Expected tiled custom associative IndexScan:\n{dump_p}"
  with pk.options(blas=False, verify=True):
    np.testing.assert_allclose(_iscan_custom_poly(small), np.cumprod(1.0 + small) - 1.0, rtol=1e-10, atol=1e-10)

  # Bitwise integer scans (xor, or, and): standalone primitive stays native parallel IndexScan
  for idtype in (np.int32, np.int64):
    xi = rng.integers(0, 1024, size=175, dtype=idtype)
    if idtype is np.int32:
      native_xor, dump_x = _inspect_after_tile_scan(
        _iscan_bitxor,
        (xi,),
        lambda f: (
          not _has_alloc_prefix(f, "ts_")
          and any(isinstance(s, ir.IndexScan) and s.parallel and s.fold.op == "bitxor" for s in ir.walk_stmts(f.body))
        ),
        blas=False,
        verify=True,
      )
      assert native_xor, f"Expected native parallel IndexScan for standalone primitive bitxor:\n{dump_x}"
    with pk.options(blas=False, verify=True):
      np.testing.assert_array_equal(_iscan_bitxor(xi), np.bitwise_xor.accumulate(xi))
      np.testing.assert_array_equal(_iscan_bitor(xi), np.bitwise_or.accumulate(xi))
      np.testing.assert_array_equal(_iscan_bitand(xi), np.bitwise_and.accumulate(xi))

  # Batched multi-axis IndexScan (axis=0 and axis=1)
  x2 = rng.standard_normal((160, 7)).astype(np.float32)
  tiled_ax0, dump_ax0 = _inspect_after_tile_scan(
    _iscan_axis0, (x2,), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert tiled_ax0, f"Expected tiled axis=0 IndexScan:\n{dump_ax0}"
  x2_t = rng.standard_normal((5, 160)).astype(np.float32)
  tiled_ax1, dump_ax1 = _inspect_after_tile_scan(
    _iscan_axis1_max, (x2_t,), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert tiled_ax1, f"Expected tiled axis=1 max IndexScan:\n{dump_ax1}"
  with pk.options(blas=False, verify=True):
    np.testing.assert_allclose(_iscan_axis0(x2), np.cumsum(x2, axis=0), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_iscan_axis1_max(x2_t), np.maximum.accumulate(x2_t, axis=1), rtol=1e-5, atol=1e-5)


def test_index_scan_recurrence_lifted_and_structured():
  rng = np.random.default_rng(102)
  T = 195
  x = rng.standard_normal(T).astype(np.float32)
  s0 = np.float32(1.25)

  # Seeded & unseeded affine IndexScan (non-associative combiner lifted to affine monoid!)
  tiled_aff, dump_aff = _inspect_after_tile_scan(
    _iscan_affine_seeded, (x, s0), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert tiled_aff, f"Expected lifted affine IndexScan:\n{dump_aff}"
  tiled_aff_u, dump_u = _inspect_after_tile_scan(
    _iscan_affine_unseeded, (x,), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert tiled_aff_u, f"Expected lifted unseeded affine IndexScan:\n{dump_u}"

  ref_seeded = np.empty(T, dtype=np.float32)
  acc = s0
  for t in range(T):
    acc = np.float32(np.float32(0.92) * acc + x[t])
    ref_seeded[t] = acc

  ref_unseeded = np.empty(T, dtype=np.float32)
  acc = x[0]
  ref_unseeded[0] = acc
  for t in range(1, T):
    acc = np.float32(np.float32(0.92) * acc + x[t])
    ref_unseeded[t] = acc

  with pk.options(blas=False, verify=True):
    np.testing.assert_allclose(_iscan_affine_seeded(x, s0), ref_seeded, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(_iscan_affine_unseeded(x), ref_unseeded, rtol=1e-4, atol=1e-4)

  # Tropical max-plus and min-plus IndexScan
  s0_max = np.float32(-1e9)
  s0_min = np.float32(1e9)
  tiled_tmax, dump_tm = _inspect_after_tile_scan(
    _iscan_tropical_max_seeded, (x, s0_max), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert tiled_tmax, f"Expected lifted tropical max-plus IndexScan:\n{dump_tm}"
  tiled_tmin, dump_tn = _inspect_after_tile_scan(
    _iscan_tropical_min_seeded, (x, s0_min), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert tiled_tmin, f"Expected lifted tropical min-plus IndexScan:\n{dump_tn}"

  ref_tmax = np.empty(T, dtype=np.float32)
  ref_tmin = np.empty(T, dtype=np.float32)
  am, an = s0_max, s0_min
  for t in range(T):
    am = np.maximum(np.float32(am + np.float32(-0.35)), x[t])
    an = np.minimum(np.float32(an + np.float32(0.35)), x[t])
    ref_tmax[t] = am
    ref_tmin[t] = an

  with pk.options(blas=False, verify=True):
    np.testing.assert_allclose(_iscan_tropical_max_seeded(x, s0_max), ref_tmax, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_iscan_tropical_min_seeded(x, s0_min), ref_tmin, rtol=1e-5, atol=1e-5)

  # Structured associative tuple scans (affine & tropical composition)
  a = rng.uniform(0.85, 0.99, size=T).astype(np.float32)
  b = rng.standard_normal(T).astype(np.float32)
  tiled_st_a, dump_sa = _inspect_after_tile_scan(
    _iscan_structured_affine, (a, b), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert tiled_st_a, f"Expected tiled structured affine IndexScan:\n{dump_sa}"
  tiled_st_t, dump_st = _inspect_after_tile_scan(
    _iscan_structured_tropical, (a, b), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert tiled_st_t, f"Expected tiled structured tropical IndexScan:\n{dump_st}"

  ref_a_out, ref_b_out = np.empty(T, np.float32), np.empty(T, np.float32)
  ref_ta_out, ref_tb_out = np.empty(T, np.float32), np.empty(T, np.float32)
  ca, cb = a[0], b[0]
  ta, tb = a[0], b[0]
  ref_a_out[0], ref_b_out[0] = ca, cb
  ref_ta_out[0], ref_tb_out[0] = ta, tb
  for t in range(1, T):
    ca, cb = np.float32(a[t] * ca), np.float32(a[t] * cb + b[t])
    ta, tb = np.float32(a[t] + ta), np.maximum(np.float32(a[t] + tb), b[t])
    ref_a_out[t], ref_b_out[t] = ca, cb
    ref_ta_out[t], ref_tb_out[t] = ta, tb

  with pk.options(blas=False, verify=True):
    ga, gb = _iscan_structured_affine(a, b)
    gta, gtb = _iscan_structured_tropical(a, b)
  np.testing.assert_allclose(ga, ref_a_out, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gb, ref_b_out, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gta, ref_ta_out, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gtb, ref_tb_out, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. ir.ForRange: Associative Scalar & Tropical Affine Recurrences
# ---------------------------------------------------------------------------


@pk.jit
def _loop_logaddexp(x, s0):
  T = x.shape[0]
  out = np.empty_like(x)
  s = s0
  for t in range(T):
    s = np.logaddexp(s, x[t])
    out[t] = s
  return out, s


@pk.jit
def _loop_bitxor(x):
  T = x.shape[0]
  out = np.empty_like(x)
  s = np.int32(0)
  for t in range(T):
    s = s ^ x[t]
    out[t] = s
  return out, s


@pk.jit
def _loop_tropical_max(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    s = np.maximum(a[t] + s, b[t])
    out[t] = s
  return out, s


@pk.jit
def _loop_tropical_max_exclusive(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    out[t] = s
    s = np.maximum(a[t] + s, b[t])
  return out, s


@pk.jit
def _loop_tropical_min(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    s = np.minimum(a[t] + s, b[t])
    out[t] = s
  return out, s


@pk.jit
def _loop_tropical_batched(a, b):
  B, T = a.shape
  out = np.empty_like(b)
  for c in range(B):
    s = np.float32(-1e9)
    for t in range(T):
      s = np.maximum(a[c, t] + s, b[c, t])
      out[c, t] = s
  return out


@pk.jit
def _loop_affine_fp16(a, b, s0):
  T = a.shape[0]
  out = np.empty_like(b)
  s = s0
  for t in range(T):
    s = a[t] * s + b[t]
    out[t] = s
  return out, s


def test_for_range_associative_and_tropical_affine():
  rng = np.random.default_rng(201)
  T = 205

  # logaddexp ForRange (float32 & float64)
  for dtype, rtol in ((np.float32, 1e-4), (np.float64, 1e-11)):
    x = rng.standard_normal(T).astype(dtype)
    s0 = dtype(-1e20)
    if dtype is np.float32:
      ok, dump = _inspect_after_tile_scan(
        _loop_logaddexp, (x, s0), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
      )
      assert ok, f"Expected tiled ForRange logaddexp:\n{dump}"
    with pk.options(blas=False, verify=True):
      out, fin = _loop_logaddexp(x, s0)
    ref = np.logaddexp.accumulate(np.concatenate([[s0], x]))[1:]
    np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(fin, ref[-1], rtol=rtol, atol=rtol)

  # bitwise xor ForRange
  xi = rng.integers(0, 65536, size=T, dtype=np.int32)
  ok_x, dump_x = _inspect_after_tile_scan(
    _loop_bitxor, (xi,), lambda f: _has_parallel_chunk_scan(f, "ts_chS"), blas=False, verify=True
  )
  assert ok_x, f"Expected tiled ForRange bitxor:\n{dump_x}"
  with pk.options(blas=False, verify=True):
    xo, xf = _loop_bitxor(xi)
  ref_x = np.bitwise_xor.accumulate(xi)
  np.testing.assert_array_equal(xo, ref_x)
  assert int(xf) == int(ref_x[-1])

  # Tropical max-plus and min-plus (float32, float64) + exclusive + batched
  # (Also verify integer tropical stays sequential so wrapping int32 overflow is exact!)
  for dtype, rtol in ((np.float32, 1e-5), (np.float64, 1e-12), (np.int32, 0)):
    if dtype is np.int32:
      a = rng.integers(-5, 3, size=T, dtype=dtype)
      b = rng.integers(-20, 20, size=T, dtype=dtype)
      s0_hi, s0_lo = dtype(-10000), dtype(10000)
    else:
      a = rng.uniform(-0.8, 0.2, size=T).astype(dtype)
      b = rng.standard_normal(T).astype(dtype)
      s0_hi, s0_lo = dtype(-5.0), dtype(5.0)
    if dtype is np.float32:
      ok_tm, dump_tm = _inspect_after_tile_scan(
        _loop_tropical_max, (a, b, s0_hi), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
      )
      assert ok_tm, f"Expected tiled tropical max-plus ForRange:\n{dump_tm}"
      ok_tn, dump_tn = _inspect_after_tile_scan(
        _loop_tropical_min, (a, b, s0_lo), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
      )
      assert ok_tn, f"Expected tiled tropical min-plus ForRange:\n{dump_tn}"
    elif dtype is np.int32:
      tiled_int_trop, dump_it = _inspect_after_tile_scan(
        _loop_tropical_max, (a, b, s0_hi), lambda f: _has_alloc_prefix(f, "ts_"), blas=False, verify=True
      )
      assert not tiled_int_trop, f"Wrapping integer tropical scan must NOT be chunk-tiled:\n{dump_it}"

    ref_max, ref_ex, ref_min = np.empty(T, dtype), np.empty(T, dtype), np.empty(T, dtype)
    sm, se, sn = s0_hi, s0_hi, s0_lo
    for t in range(T):
      sm = max(dtype(a[t] + sm), b[t])
      ref_max[t] = sm
      ref_ex[t] = se
      se = max(dtype(a[t] + se), b[t])
      sn = min(dtype(a[t] + sn), b[t])
      ref_min[t] = sn
    with pk.options(blas=False, verify=True):
      om, fm = _loop_tropical_max(a, b, s0_hi)
      oe, fe = _loop_tropical_max_exclusive(a, b, s0_hi)
      on, fn = _loop_tropical_min(a, b, s0_lo)
    if dtype is np.int32:
      np.testing.assert_array_equal(om, ref_max)
      np.testing.assert_array_equal(oe, ref_ex)
      np.testing.assert_array_equal(on, ref_min)
      assert int(fm) == int(sm) and int(fe) == int(se) and int(fn) == int(sn)
    else:
      np.testing.assert_allclose(om, ref_max, rtol=rtol, atol=rtol)
      np.testing.assert_allclose(fm, sm, rtol=rtol, atol=rtol)
      np.testing.assert_allclose(oe, ref_ex, rtol=rtol, atol=rtol)
      np.testing.assert_allclose(fe, se, rtol=rtol, atol=rtol)
      np.testing.assert_allclose(on, ref_min, rtol=rtol, atol=rtol)
      np.testing.assert_allclose(fn, sn, rtol=rtol, atol=rtol)

  # Regression test: wrapping int32 overflow in max(a[t] + s, b[t]) must match sequential exactly
  a_ov = np.zeros(129, dtype=np.int32)
  b_ov = np.zeros_like(a_ov)
  b_ov[0] = 5
  a_ov[1] = 1
  s0_ov = np.int32(2147483647)  # INT32_MAX
  ref_ov = np.empty_like(b_ov)
  with np.errstate(over="ignore"):
    s_ov = s0_ov
    for t in range(len(a_ov)):
      s_ov = max(np.int32(a_ov[t] + s_ov), b_ov[t])
      ref_ov[t] = s_ov
  with pk.options(blas=False, verify=True):
    got_ov, fin_ov = _loop_tropical_max(a_ov, b_ov, s0_ov)
  np.testing.assert_array_equal(got_ov, ref_ov)
  assert int(got_ov[64]) == 0 and int(fin_ov) == 0

  # Float32 tropical affine with -inf / +inf initial states (no unexpected NaN)
  a_inf = rng.uniform(-0.5, 0.2, size=140).astype(np.float32)
  b_inf = rng.standard_normal(140).astype(np.float32)
  ref_max_inf = np.empty(140, dtype=np.float32)
  ref_min_inf = np.empty(140, dtype=np.float32)
  sm_i, sn_i = np.float32(-np.inf), np.float32(np.inf)
  for t in range(140):
    sm_i = np.maximum(np.float32(a_inf[t] + sm_i), b_inf[t])
    sn_i = np.minimum(np.float32(a_inf[t] + sn_i), b_inf[t])
    ref_max_inf[t] = sm_i
    ref_min_inf[t] = sn_i
  with pk.options(blas=False, verify=True):
    om_i, fm_i = _loop_tropical_max(a_inf, b_inf, np.float32(-np.inf))
    on_i, fn_i = _loop_tropical_min(a_inf, b_inf, np.float32(np.inf))
  np.testing.assert_allclose(om_i, ref_max_inf, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(fm_i, sm_i, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(on_i, ref_min_inf, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(fn_i, sn_i, rtol=1e-5, atol=1e-5)

  # Batched 2D tropical affine
  a2 = rng.uniform(-0.8, 0.2, size=(5, 180)).astype(np.float32)
  b2 = rng.standard_normal((5, 180)).astype(np.float32)
  ok_tb, dump_tb = _inspect_after_tile_scan(
    _loop_tropical_batched, (a2, b2), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert ok_tb, f"Expected tiled batched tropical affine:\n{dump_tb}"
  ref_b = np.empty_like(b2)
  for c in range(5):
    s = np.float32(-1e9)
    for t in range(180):
      s = np.maximum(np.float32(a2[c, t] + s), b2[c, t])
      ref_b[c, t] = s
  with pk.options(blas=False, verify=True):
    np.testing.assert_allclose(_loop_tropical_batched(a2, b2), ref_b, rtol=1e-5, atol=1e-5)

  # Float16 scalar affine (accumulating chunk transition in float32)
  a16 = rng.uniform(0.85, 0.95, size=140).astype(np.float16)
  b16 = (rng.standard_normal(140) * 0.25).astype(np.float16)
  s0_16 = np.float16(0.5)
  ok_16, dump_16 = _inspect_after_tile_scan(
    _loop_affine_fp16, (a16, b16, s0_16), lambda f: _has_parallel_chunk_scan(f, "ts_chA"), blas=False, verify=True
  )
  assert ok_16, f"Expected tiled float16 scalar affine:\n{dump_16}"
  ref16 = np.empty(140, dtype=np.float32)
  s32 = np.float32(s0_16)
  for t in range(140):
    s32 = np.float32(a16[t]) * s32 + np.float32(b16[t])
    ref16[t] = s32
  with pk.options(blas=False, verify=True):
    o16, f16 = _loop_affine_fp16(a16, b16, s0_16)
  np.testing.assert_allclose(o16.astype(np.float32), ref16, rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(np.float32(f16), ref16[-1], rtol=2e-2, atol=2e-2)


# ---------------------------------------------------------------------------
# 3. Coupled k-State Linear/Affine Recurrences (Complex SSM, 2nd-Order IIR, 3-State)
# ---------------------------------------------------------------------------


@pk.jit
def _loop_complex_ssm(ar, ai, br, bi):
  T = ar.shape[0]
  or_ = np.empty_like(br)
  oi_ = np.empty_like(bi)
  sr = ar[0] * np.float32(0.0)
  si = ai[0] * np.float32(0.0)
  for t in range(T):
    nsr = ar[t] * sr - ai[t] * si + br[t]
    nsi = ai[t] * sr + ar[t] * si + bi[t]
    sr = nsr
    si = nsi
    or_[t] = sr
    oi_[t] = si
  return or_, oi_, sr, si


@pk.jit
def _loop_complex_ssm_batched(ar, ai, br, bi):
  B, T = ar.shape
  or_ = np.empty_like(br)
  oi_ = np.empty_like(bi)
  for b in range(B):
    sr = np.float32(0.0)
    si = np.float32(0.0)
    for t in range(T):
      nsr = ar[b, t] * sr - ai[b, t] * si + br[b, t]
      nsi = ai[b, t] * sr + ar[b, t] * si + bi[b, t]
      sr = nsr
      si = nsi
      or_[b, t] = sr
      oi_[b, t] = si
  return or_, oi_


@pk.jit
def _loop_iir2(a1, a2, x):
  T = x.shape[0]
  out = np.empty_like(x)
  y1 = a1 * x[0] * np.float32(0.0)
  y2 = a2 * x[0] * np.float32(0.0)
  for t in range(T):
    y = a1 * y1 + a2 * y2 + x[t]
    y2 = y1
    y1 = y
    out[t] = y
  return out, y1, y2


@pk.jit
def _loop_kalman_3state(a, b, c, u):
  T = u.shape[0]
  out = np.empty_like(u)
  x0 = u[0] * np.float32(0.0)
  x1 = u[0] * np.float32(0.0)
  x2 = u[0] * np.float32(0.0)
  for t in range(T):
    nx0 = a * x0 + np.float32(0.1) * x1 + u[t]
    nx1 = np.float32(-0.05) * x0 + b * x1 + np.float32(0.08) * x2
    nx2 = np.float32(0.04) * x1 + c * x2
    x0 = nx0
    x1 = nx1
    x2 = nx2
    out[t] = x0 + np.float32(0.5) * x1 - np.float32(0.25) * x2
  return out, x0, x1, x2


def test_coupled_kstate_complex_ssm_iir2_and_3state():
  rng = np.random.default_rng(301)

  # Complex SSM (float32 and float64)
  for dtype, rtol in ((np.float32, 1e-4), (np.float64, 1e-11)):
    T = 185
    mag = rng.uniform(0.85, 0.98, size=T)
    ang = rng.uniform(-0.4, 0.4, size=T)
    ar = (mag * np.cos(ang)).astype(dtype)
    ai = (mag * np.sin(ang)).astype(dtype)
    br = rng.standard_normal(T).astype(dtype)
    bi = rng.standard_normal(T).astype(dtype)
    if dtype is np.float32:
      ok, dump = _inspect_after_tile_scan(
        _loop_complex_ssm, (ar, ai, br, bi), lambda f: _has_parallel_chunk_scan(f, "ts_chM"), blas=False, verify=True
      )
      assert ok, f"Expected tiled complex SSM:\n{dump}"

    ref_r, ref_i = np.empty(T, dtype), np.empty(T, dtype)
    sr, si = dtype(0.0), dtype(0.0)
    for t in range(T):
      nsr = ar[t] * sr - ai[t] * si + br[t]
      nsi = ai[t] * sr + ar[t] * si + bi[t]
      sr, si = dtype(nsr), dtype(nsi)
      ref_r[t], ref_i[t] = sr, si

    with pk.options(blas=False, verify=True):
      gr, gi, gsr, gsi = _loop_complex_ssm(ar, ai, br, bi)
    np.testing.assert_allclose(gr, ref_r, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(gi, ref_i, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(gsr, sr, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(gsi, si, rtol=rtol, atol=rtol)

  # Batched 2D Complex SSM
  B, T = 4, 150
  mag2 = rng.uniform(0.85, 0.98, size=(B, T))
  ang2 = rng.uniform(-0.3, 0.3, size=(B, T))
  ar2 = (mag2 * np.cos(ang2)).astype(np.float32)
  ai2 = (mag2 * np.sin(ang2)).astype(np.float32)
  br2 = rng.standard_normal((B, T)).astype(np.float32)
  bi2 = rng.standard_normal((B, T)).astype(np.float32)
  ok_cb, dump_cb = _inspect_after_tile_scan(
    _loop_complex_ssm_batched,
    (ar2, ai2, br2, bi2),
    lambda f: _has_parallel_chunk_scan(f, "ts_chM"),
    blas=False,
    verify=True,
  )
  assert ok_cb, f"Expected tiled batched complex SSM:\n{dump_cb}"
  ref_r2, ref_i2 = np.empty_like(br2), np.empty_like(bi2)
  for b in range(B):
    sr, si = np.float32(0.0), np.float32(0.0)
    for t in range(T):
      sr, si = (
        np.float32(ar2[b, t] * sr - ai2[b, t] * si + br2[b, t]),
        np.float32(ai2[b, t] * sr + ar2[b, t] * si + bi2[b, t]),
      )
      ref_r2[b, t], ref_i2[b, t] = sr, si
  with pk.options(blas=False, verify=True):
    gr2, gi2 = _loop_complex_ssm_batched(ar2, ai2, br2, bi2)
  np.testing.assert_allclose(gr2, ref_r2, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(gi2, ref_i2, rtol=1e-4, atol=1e-4)

  # 2nd-order IIR filter (float32 and float64)
  for dtype, rtol in ((np.float32, 1e-4), (np.float64, 1e-11)):
    x = rng.standard_normal(190).astype(dtype)
    a1, a2 = dtype(1.1), dtype(-0.35)
    if dtype is np.float32:
      ok_i2, dump_i2 = _inspect_after_tile_scan(
        _loop_iir2, (a1, a2, x), lambda f: _has_parallel_chunk_scan(f, "ts_chM"), blas=False, verify=True
      )
      assert ok_i2, f"Expected tiled 2nd-order IIR:\n{dump_i2}"
    ref = np.empty_like(x)
    y1, y2 = dtype(0.0), dtype(0.0)
    for t in range(len(x)):
      y = dtype(a1 * y1 + a2 * y2 + x[t])
      y2, y1 = y1, y
      ref[t] = y
    with pk.options(blas=False, verify=True):
      out, fy1, fy2 = _loop_iir2(a1, a2, x)
    np.testing.assert_allclose(out, ref, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(fy1, y1, rtol=rtol, atol=rtol)
    np.testing.assert_allclose(fy2, y2, rtol=rtol, atol=rtol)

  # 3-state linear coupled recurrence (with linear readout!)
  u = rng.standard_normal(165).astype(np.float32)
  a_k, b_k, c_k = np.float32(0.85), np.float32(0.9), np.float32(0.8)
  ok_k3, dump_k3 = _inspect_after_tile_scan(
    _loop_kalman_3state,
    (a_k, b_k, c_k, u),
    lambda f: _has_parallel_chunk_scan(f, "ts_chM"),
    blas=False,
    verify=True,
  )
  assert ok_k3, f"Expected tiled 3-state Kalman recurrence:\n{dump_k3}"
  ref_k = np.empty_like(u)
  x0 = x1 = x2 = np.float32(0.0)
  for t in range(len(u)):
    nx0 = np.float32(a_k * x0 + 0.1 * x1 + u[t])
    nx1 = np.float32(-0.05 * x0 + b_k * x1 + 0.08 * x2)
    nx2 = np.float32(0.04 * x1 + c_k * x2)
    x0, x1, x2 = nx0, nx1, nx2
    ref_k[t] = np.float32(x0 + 0.5 * x1 - 0.25 * x2)
  with pk.options(blas=False, verify=True):
    ko, kx0, kx1, kx2 = _loop_kalman_3state(a_k, b_k, c_k, u)
  np.testing.assert_allclose(ko, ref_k, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(kx0, x0, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(kx1, x1, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(kx2, x2, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Vector-Gated GLA / Diagonal SSM & Vector Tropical Recurrences
# ---------------------------------------------------------------------------


@pk.jit
def _loop_vec_gla(a, b):
  T, D = a.shape
  out = np.empty_like(b)
  s = np.zeros((D,), dtype=a.dtype)
  for t in range(T):
    s = a[t] * s + b[t]
    out[t] = s
  return out, s


@pk.jit
def _loop_vec_tropical(a, b):
  T, D = a.shape
  out = np.empty_like(b)
  s = np.full((D,), np.float32(-1e9), dtype=np.float32)
  for t in range(T):
    s = np.maximum(a[t] + s, b[t])
    out[t] = s
  return out, s


def test_vector_gated_gla_and_tropical():
  rng = np.random.default_rng(401)
  T, D = 155, 24

  for dtype, rtol, atol in ((np.float32, 1e-4, 1e-4), (np.float64, 1e-11, 1e-11), (np.float16, 2e-2, 2e-2)):
    a = rng.uniform(0.75, 0.96, size=(T, D)).astype(dtype)
    a[23, 5] = dtype(0.0)
    a[88, 11] = dtype(-0.5)
    b = (rng.standard_normal((T, D)) * 0.25).astype(dtype)
    if dtype is np.float32:
      ok, dump = _inspect_after_tile_scan(
        _loop_vec_gla, (a, b), lambda f: _has_parallel_chunk_scan(f, "ts_vchA"), blas=False, verify=True
      )
      assert ok, f"Expected tiled vector-gated GLA:\n{dump}"

    ref_out = np.empty((T, D), dtype=np.float64)
    s = np.zeros((D,), dtype=np.float64)
    for t in range(T):
      s = a[t].astype(np.float64) * s + b[t].astype(np.float64)
      ref_out[t] = s

    with pk.options(blas=False, verify=True):
      out, s_fin = _loop_vec_gla(a, b)
    assert out.dtype == dtype and s_fin.dtype == dtype
    np.testing.assert_allclose(out.astype(np.float64), ref_out, rtol=rtol, atol=atol)
    np.testing.assert_allclose(s_fin.astype(np.float64), s, rtol=rtol, atol=atol)

  # Vector tropical max-plus
  at = rng.uniform(-0.8, 0.2, size=(T, D)).astype(np.float32)
  bt = rng.standard_normal((T, D)).astype(np.float32)
  ok_vt, dump_vt = _inspect_after_tile_scan(
    _loop_vec_tropical, (at, bt), lambda f: _has_parallel_chunk_scan(f, "ts_vchA"), blas=False, verify=True
  )
  assert ok_vt, f"Expected tiled vector tropical scan:\n{dump_vt}"
  ref_vt = np.empty((T, D), dtype=np.float32)
  sv = np.full((D,), np.float32(-1e9), dtype=np.float32)
  for t in range(T):
    sv = np.maximum(at[t] + sv, bt[t])
    ref_vt[t] = sv
  with pk.options(blas=False, verify=True):
    ov, fv = _loop_vec_tropical(at, bt)
  np.testing.assert_allclose(ov, ref_vt, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(fv, sv, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. General Matrix-State Linear Recurrence (S_t = A_t @ S_{t-1} + B_t)
# ---------------------------------------------------------------------------


@pk.jit
def _loop_mat_linear_2d(A, B):
  T = A.shape[0]
  M = A.shape[1]
  N = B.shape[2]
  out = np.empty((T, M, N), dtype=A.dtype)
  S = np.zeros((M, N), dtype=A.dtype)
  for t in range(T):
    S = A[t] @ S + B[t]
    out[t] = S
  return out, S


@pk.jit
def _loop_mat_linear_1d(A, b):
  T = A.shape[0]
  M = A.shape[1]
  out = np.empty((T, M), dtype=A.dtype)
  s = np.zeros((M,), dtype=A.dtype)
  for t in range(T):
    s = A[t] @ s + b[t]
    out[t] = s
  return out, s


def test_general_matrix_state_linear_recurrence():
  rng = np.random.default_rng(501)
  T, M, N = 110, 4, 6

  for dtype, rtol, atol in ((np.float32, 1e-4, 1e-4), (np.float64, 1e-11, 1e-11), (np.float16, 2e-2, 2e-2)):
    # Contractive transition matrices A[t] = 0.85 * I + small perturbation
    A = (0.85 * np.eye(M)[None, :, :] + 0.05 * rng.standard_normal((T, M, M))).astype(dtype)
    B = (0.25 * rng.standard_normal((T, M, N))).astype(dtype)
    if dtype is np.float32:
      ok, dump = _inspect_after_tile_scan(
        _loop_mat_linear_2d, (A, B), lambda f: _has_parallel_chunk_scan(f, "ts_mchP"), blas=False, verify=True
      )
      assert ok, f"Expected tiled matrix-state recurrence:\n{dump}"

    ref_out = np.empty((T, M, N), dtype=np.float64)
    S = np.zeros((M, N), dtype=np.float64)
    for t in range(T):
      S = A[t].astype(np.float64) @ S + B[t].astype(np.float64)
      ref_out[t] = S

    with pk.options(blas=False, verify=True):
      out, S_fin = _loop_mat_linear_2d(A, B)
    assert out.dtype == dtype and S_fin.dtype == dtype
    np.testing.assert_allclose(out.astype(np.float64), ref_out, rtol=rtol, atol=atol)
    np.testing.assert_allclose(S_fin.astype(np.float64), S, rtol=rtol, atol=atol)

  # 1D matrix-vector recurrence s_t = A[t] @ s_{t-1} + b[t]
  A1 = (0.85 * np.eye(M)[None, :, :] + 0.05 * rng.standard_normal((T, M, M))).astype(np.float32)
  b1 = (0.25 * rng.standard_normal((T, M))).astype(np.float32)
  ok_1d, dump_1d = _inspect_after_tile_scan(
    _loop_mat_linear_1d, (A1, b1), lambda f: _has_parallel_chunk_scan(f, "ts_mchP"), blas=False, verify=True
  )
  assert ok_1d, f"Expected tiled 1D matrix-vector recurrence:\n{dump_1d}"
  ref_1d = np.empty((T, M), dtype=np.float64)
  s1 = np.zeros((M,), dtype=np.float64)
  for t in range(T):
    s1 = A1[t].astype(np.float64) @ s1 + b1[t].astype(np.float64)
    ref_1d[t] = s1
  with pk.options(blas=False, verify=True):
    o1, f1 = _loop_mat_linear_1d(A1, b1)
  np.testing.assert_allclose(o1, ref_1d, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(f1, s1, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# 6. Extended Mamba-2 SSD: Float16/BFloat16 & Vector-Gated Decay (GLA)
# ---------------------------------------------------------------------------


@pk.jit
def _ssd_scalar_decay_typed(q, k, v, a):
  T = q.shape[0]
  D = k.shape[1]
  V = v.shape[1]
  out = np.empty((T, V), dtype=q.dtype)
  S = np.zeros((D, V), dtype=q.dtype)
  for t in range(T):
    S = a[t] * S + k[t][:, None] * v[t][None, :]
    out[t] = q[t] @ S
  return out, S


@pk.jit
def _ssd_vector_decay_typed(q, k, v, a):
  T = q.shape[0]
  D = k.shape[1]
  V = v.shape[1]
  out = np.empty((T, V), dtype=q.dtype)
  S = np.zeros((D, V), dtype=q.dtype)
  for t in range(T):
    S = a[t][:, None] * S + k[t][:, None] * v[t][None, :]
    out[t] = q[t] @ S
  return out, S


def test_ssd_float16_and_vector_gated_decay():
  rng = np.random.default_rng(601)
  T, D, V = 145, 16, 20

  # 1. Float16 scalar-decay SSD (chunk states & GEMMs accumulated in Float32!)
  q16 = (rng.standard_normal((T, D)) * 0.2).astype(np.float16)
  k16 = (rng.standard_normal((T, D)) * 0.2).astype(np.float16)
  v16 = (rng.standard_normal((T, V)) * 0.2).astype(np.float16)
  a16 = rng.uniform(0.75, 0.96, size=(T,)).astype(np.float16)
  a16[19] = np.float16(0.0)  # division-free reset
  a16[85] = np.float16(-0.5)  # negative oscillatory decay

  def _check_fp32_ssd_accum(fn: ir.Function) -> bool:
    yi = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("ssd_Yi")]
    sin = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("ssd_Sin")]
    return bool(yi) and bool(sin) and yi[0].var.type.elt is Float32 and sin[0].var.type.elt is Float32

  ok_16, dump_16 = _inspect_after_tile_scan(
    _ssd_scalar_decay_typed, (q16, k16, v16, a16), _check_fp32_ssd_accum, blas=False, verify=True
  )
  assert ok_16, f"Expected Float16 SSD with Float32 chunk accumulation:\n{dump_16}"

  ref_out = np.empty((T, V), dtype=np.float32)
  S = np.zeros((D, V), dtype=np.float32)
  for t in range(T):
    S = np.float32(a16[t]) * S + np.outer(k16[t].astype(np.float32), v16[t].astype(np.float32))
    ref_out[t] = q16[t].astype(np.float32) @ S

  with pk.options(blas=False, verify=True):
    out16, s16 = _ssd_scalar_decay_typed(q16, k16, v16, a16)
  assert out16.dtype == np.float16 and s16.dtype == np.float16
  np.testing.assert_allclose(out16.astype(np.float32), ref_out, rtol=2e-2, atol=2e-2)
  np.testing.assert_allclose(s16.astype(np.float32), S, rtol=2e-2, atol=2e-2)

  # 2. Vector-gated decay SSD (GLA) in Float32, Float64, and Float16
  for dtype, rtol, atol in ((np.float32, 1e-4, 1e-4), (np.float64, 1e-11, 1e-11), (np.float16, 2e-2, 2e-2)):
    qv = (rng.standard_normal((T, D)) * 0.2).astype(dtype)
    kv = (rng.standard_normal((T, D)) * 0.2).astype(dtype)
    vv = (rng.standard_normal((T, V)) * 0.2).astype(dtype)
    av = rng.uniform(0.75, 0.96, size=(T, D)).astype(dtype)
    av[15, 3] = dtype(0.0)  # per-channel hard reset
    av[92, 7] = dtype(-0.5)  # per-channel negative decay

    if dtype is np.float32:
      ok_vd, dump_vd = _inspect_after_tile_scan(
        _ssd_vector_decay_typed,
        (qv, kv, vv, av),
        lambda f: _has_parallel_chunk_scan(f, "ssd_Yi") and _has_alloc_prefix(f, "ssd_Qcum"),
        blas=False,
        verify=True,
      )
      assert ok_vd, f"Expected chunked vector-decay SSD (GLA):\n{dump_vd}"

    ref_vout = np.empty((T, V), dtype=np.float64)
    Sv = np.zeros((D, V), dtype=np.float64)
    for t in range(T):
      Sv = av[t].astype(np.float64)[:, None] * Sv + np.outer(kv[t].astype(np.float64), vv[t].astype(np.float64))
      ref_vout[t] = qv[t].astype(np.float64) @ Sv

    with pk.options(blas=False, verify=True):
      ov, sv_fin = _ssd_vector_decay_typed(qv, kv, vv, av)
    assert ov.dtype == dtype and sv_fin.dtype == dtype
    np.testing.assert_allclose(ov.astype(np.float64), ref_vout, rtol=rtol, atol=atol)
    np.testing.assert_allclose(sv_fin.astype(np.float64), Sv, rtol=rtol, atol=atol)


def test_ssd_bfloat16_ir_and_optional_execution():
  """Verify BFloat16 Mamba-2 SSD tiles with Float32 chunk accumulation and passes IR verification."""
  # Construct canonical BFloat16 SSD IR directly (always runs even without ml_dtypes installed)
  T = ir.Var("T", Int64)
  D = ir.Var("D", Int64)
  V = ir.Var("V", Int64)
  q_buf = ir.Var("q", BufType(BFloat16))
  k_buf = ir.Var("k", BufType(BFloat16))
  v_buf = ir.Var("v", BufType(BFloat16))
  a_buf = ir.Var("a", BufType(BFloat16))
  out_buf = ir.Var("out", BufType(BFloat16))
  s_init = ir.Var("s0", BufType(BFloat16))
  s_buf = ir.Var("S", BufType(BFloat16))
  keep_buf = ir.Var("keep", BufType(BFloat16))
  s_next = ir.Var("S_next", BufType(BFloat16))
  tmp_buf = ir.Var("tmp", BufType(Float32))

  fn_scope = ir.Scope("fn")
  fn_scope.owned.extend([out_buf, s_init, keep_buf])
  t_v = ir.Var("t", Int64)
  d_v, v_v = ir.Var("d", Int64), ir.Var("v", Int64)
  rv_v, rk_v, cv_v = ir.Var("rv", Int64), ir.Var("rk", Int64), ir.Var("cv", Int64)

  upd_scope = ir.Scope("loop")
  s_pos = ops.iadd(ops.imul(d_v, V), v_v)
  upd_val = ops.prim(
    "add",
    (
      ops.prim("mul", (ir.Load(a_buf, t_v), ir.Load(s_buf, s_pos)), BFloat16),
      ops.prim(
        "mul",
        (ir.Load(k_buf, ops.iadd(ops.imul(t_v, D), d_v)), ir.Load(v_buf, ops.iadd(ops.imul(t_v, V), v_v))),
        BFloat16,
      ),
    ),
    BFloat16,
  )
  upd_map = ir.IndexMap((D, V), (d_v, v_v), [ir.Store(s_next, s_pos, upd_val), ir.ReleaseScope(upd_scope)], upd_scope)

  read_scope = ir.Scope("loop")
  fa, fb, fres = ir.Var("fa", Float32), ir.Var("fb", Float32), ir.Var("fres", Float32)
  fprod = ir.Var("fp", Float32)
  r_red = ir.IndexReduce(
    (D,),
    (rk_v,),
    [
      ir.Assign(
        fprod,
        ops.prim(
          "mul",
          (
            ops.cast(ir.Load(q_buf, ops.iadd(ops.imul(t_v, D), rk_v)), Float32),
            ops.cast(ir.Load(s_next, ops.iadd(ops.imul(rk_v, V), rv_v)), Float32),
          ),
          Float32,
        ),
      )
    ],
    [ir.Fold(fres, fprod, fa, fb, [], ops.prim("add", (fa, fb), Float32), ir.Const(0.0, Float32), op="add")],
    ir.Scope("loop"),
    read_scope,
  )
  read_map = ir.IndexMap((V,), (rv_v,), [r_red, ir.Store(tmp_buf, rv_v, fres), ir.ReleaseScope(read_scope)], read_scope)

  copy_scope = ir.Scope("loop")
  copy_map = ir.IndexMap(
    (V,),
    (cv_v,),
    [
      ir.Store(out_buf, ops.iadd(ops.imul(t_v, V), cv_v), ops.cast(ir.Load(tmp_buf, cv_v), BFloat16)),
      ir.ReleaseScope(copy_scope),
    ],
    copy_scope,
  )

  loop_scope = ir.Scope("loop")
  loop_scope.owned.extend([s_next, tmp_buf])
  loop = ir.ForRange(
    t_v,
    ops.ZERO,
    T,
    ops.ONE,
    [
      ir.Alloc(s_next, ops.imul(D, V), zero=False),
      upd_map,
      ir.Alloc(tmp_buf, V, zero=False),
      read_map,
      copy_map,
      ir.Assign(s_buf, s_next),
      ir.Incref(s_next),
      ir.Release(keep_buf),
      ir.Assign(keep_buf, s_next),
      ir.Release(s_next),
      ir.Release(tmp_buf),
      ir.ReleaseScope(loop_scope),
    ],
    loop_scope,
  )
  q_off, k_off = ir.Var("q_off", Int64), ir.Var("k_off", Int64)
  v_off, a_off = ir.Var("v_off", Int64), ir.Var("a_off", Int64)
  fn = ir.Function(
    name="ssd_bf16_test",
    params=[
      ir.ArrayParam(q_buf, q_off, (T, D), None),
      ir.ArrayParam(k_buf, k_off, (T, D), None),
      ir.ArrayParam(v_buf, v_off, (T, V), None),
      ir.ArrayParam(a_buf, a_off, (T,), None),
    ],
    body=[
      ir.Alloc(out_buf, ops.imul(T, V), zero=False),
      ir.Alloc(s_init, ops.imul(D, V), zero=True),
      ir.Assign(s_buf, s_init),
      ir.Assign(keep_buf, ir.Null(BufType(BFloat16))),
      loop,
      ir.Incref(out_buf),
      ir.Incref(s_buf),
    ],
    results=[
      ir.ArrayResult(out_buf, ops.ZERO, (T, V), (V, ops.ONE), BFloat16),
      ir.ArrayResult(s_buf, ops.ZERO, (D, V), (V, ops.ONE), BFloat16),
    ],
    scope=fn_scope,
  )

  class _Opts:
    tiling = True
    target = None

  verify(fn, "before tile_scans")
  tile_scan.tile_scans(fn, _Opts())
  verify(fn, "after tile_scans")

  yi = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("ssd_Yi")]
  sin = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("ssd_Sin")]
  sfin = [s for s in ir.walk_stmts(fn.body) if isinstance(s, ir.Alloc) and s.var.name.startswith("ssd_Sfin")]
  assert yi and yi[0].var.type.elt is Float32
  assert sin and sin[0].var.type.elt is Float32
  assert sfin and sfin[0].var.type.elt is BFloat16

  # Also run live execution when ml_dtypes is installed
  try:
    from ml_dtypes import bfloat16
  except ImportError:
    return
  rng = np.random.default_rng(602)
  qb = (rng.standard_normal((130, 8)) * 0.2).astype(bfloat16)
  kb = (rng.standard_normal((130, 8)) * 0.2).astype(bfloat16)
  vb = (rng.standard_normal((130, 12)) * 0.2).astype(bfloat16)
  ab = rng.uniform(0.75, 0.95, size=(130,)).astype(bfloat16)
  ref_b = np.empty((130, 12), dtype=np.float32)
  Sb = np.zeros((8, 12), dtype=np.float32)
  for t in range(130):
    Sb = np.float32(ab[t]) * Sb + np.outer(kb[t].astype(np.float32), vb[t].astype(np.float32))
    ref_b[t] = qb[t].astype(np.float32) @ Sb
  with pk.options(blas=False, verify=True):
    ob, sb_fin = _ssd_scalar_decay_typed(qb, kb, vb, ab)
  np.testing.assert_allclose(ob.astype(np.float32), ref_b, rtol=5e-2, atol=5e-2)
  np.testing.assert_allclose(sb_fin.astype(np.float32), Sb, rtol=5e-2, atol=5e-2)


# ---------------------------------------------------------------------------
# 7. Soundness (Non-Associative Stays Sequential) & Multicore Parity
# ---------------------------------------------------------------------------


@pk.jit
def _loop_nonlinear_tanh(a, b):
  T = a.shape[0]
  out = np.empty_like(b)
  s = np.float32(0.0)
  for t in range(T):
    s = np.tanh(a[t] * s + b[t])
    out[t] = s
  return out, s


def test_nonlinear_recurrence_stays_sequential():
  rng = np.random.default_rng(701)
  a = rng.uniform(0.5, 0.9, size=140).astype(np.float32)
  b = rng.standard_normal(140).astype(np.float32)
  tiled, dump = _inspect_after_tile_scan(
    _loop_nonlinear_tanh, (a, b), lambda f: _has_alloc_prefix(f, "ts_", "ssd_"), blas=False, verify=True
  )
  assert not tiled, f"Nonlinear tanh recurrence must NOT be tiled:\n{dump}"
  ref = np.empty_like(b)
  s = np.float32(0.0)
  for t in range(140):
    s = np.float32(np.tanh(np.float32(a[t] * s + b[t])))
    ref[t] = s
  with pk.options(blas=False, verify=True):
    out, fin = _loop_nonlinear_tanh(a, b)
  np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(fin, s, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.name != "posix", reason="multicore backend uses POSIX threads")
def test_multicore_parallel_parity():
  rng = np.random.default_rng(801)
  T = 220
  a = rng.uniform(-0.5, 0.2, size=T).astype(np.float32)
  b = rng.standard_normal(T).astype(np.float32)
  ar = (0.9 * np.cos(rng.uniform(-0.3, 0.3, size=T))).astype(np.float32)
  ai = (0.9 * np.sin(rng.uniform(-0.3, 0.3, size=T))).astype(np.float32)
  av = rng.uniform(0.8, 0.95, size=(T, 12)).astype(np.float32)
  bv = rng.standard_normal((T, 12)).astype(np.float32)

  with pk.options(backend="c", blas=False, verify=True):
    c_trop, _ = _loop_tropical_max(a, b, np.float32(-1e9))
    c_cssm_r, c_cssm_i, _, _ = _loop_complex_ssm(ar, ai, a, b)
    c_vg, _ = _loop_vec_gla(av, bv)
    c_iscan = _iscan_affine_seeded(b, np.float32(0.5))

  with pk.options(backend="multicore", num_threads=4, blas=False, verify=True):
    m_trop, _ = _loop_tropical_max(a, b, np.float32(-1e9))
    m_cssm_r, m_cssm_i, _, _ = _loop_complex_ssm(ar, ai, a, b)
    m_vg, _ = _loop_vec_gla(av, bv)
    m_iscan = _iscan_affine_seeded(b, np.float32(0.5))

  np.testing.assert_allclose(m_trop, c_trop, rtol=1e-5, atol=1e-5)
  np.testing.assert_allclose(m_cssm_r, c_cssm_r, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(m_cssm_i, c_cssm_i, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(m_vg, c_vg, rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(m_iscan, c_iscan, rtol=1e-4, atol=1e-4)
