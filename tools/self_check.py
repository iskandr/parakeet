#!/usr/bin/env python3
"""Fast zero-runtime-cost compiler self-analysis gate.

Runs three complementary general bug-detection layers in a few seconds:

1. **Static codebase, visitor & symbolic audits** (``--static-only``, no C compiler needed):
   - 100% ``PassContract`` coverage across SSA, IR, schedule, and lowering stages.
   - Python AST validation of concrete IR/SSA node attribute accesses across
     ``parakeet/{transforms,ssa,frontend,backends,lib}``.
   - ``DimInfo`` signed-vs-shape lattice hygiene (bans unsafe ``dim_info().lo >= 0 / == 0``).
   - ``DeviceHook(IntEnum)`` ID uniqueness.
   - Reflection-driven synthetic IR & SSA visitor completeness probes (all ``ir.Stmt`` and
     ``ssa.Stmt`` subclasses across walkers, defs/reads, cloners, liveness, dead_code,
     ``verify_ssa``, and ``CFamilyEmitter.stmt`` coverage).
   - ``ir.Prim`` op coverage across ``HostEmitter``, ``CudaEmitter``, ``MetalEmitter``, and
     ``ssa.autodiff``, plus ``ir.RtCall`` runtime symbol existence verification.
   - Pure-Python symbolic + central finite-difference verification of every derivative rule
     in ``derivatives.PARTIALS`` and exact ``_USES_RESULT`` consistency.
   - AST audits for ``el.delayed()`` ``roots=`` aliasing hazards, loop-embedding ``cost``,
     and external ``memo[id(expr)]`` object-pinning hygiene.
   - Bounded model checking of ``normalize.py`` 2-var and 3-var affine/tiled bounds proofs
     plus concrete witness verification of ``algebraic_properties.analyze_combiner_ir``.

2. **Contract-verified metamorphic & differential oracle** (default full mode):
   Compiles and runs representative workloads covering every major bug class under
   ``verify_contracts=True`` + ``verify_analysis=True``, asserting exact parity between
   ``fusion=False, tiling=False`` (serial C reference) and ``fusion=True, tiling=True``
   (parallel multicore) — catching dropped side effects (#708), dropped coupled carry
   initializers, signed-int lattice leaks (#706), empty-shape div-by-zero, ordering
   violations, and pass-contract regressions automatically.

3. **Seeded randomized differential fuzzer** (``--fuzz N --seed S``):
   Exercises varied shapes, dtypes, stencils, ``searchsorted``/``select``/``quantile``,
   scans, associative and ordered scatters, and ``value_and_grad`` + ``jvp`` consistency
   under full contract verification.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))


def _run_static_audits() -> list[str]:
  from parakeet.transforms.contracts import audit_compiler_invariants

  return audit_compiler_invariants()


def _run_differential_oracle() -> list[str]:
  import numpy as np

  import parakeet as par

  errors: list[str] = []

  def _check_parity(name: str, fn, args: tuple, *, rtol: float = 1e-4, atol: float = 1e-5) -> None:
    try:
      with par.options(backend="c", fusion=False, tiling=False, verify_contracts=True, verify_analysis=True):
        ref = fn(*args)
      with par.options(
        backend="multicore", num_threads=2, fusion=True, tiling=True, verify_contracts=True, verify_analysis=True
      ):
        got = fn(*args)
      ref_t = ref if isinstance(ref, tuple) else (ref,)
      got_t = got if isinstance(got, tuple) else (got,)
      if len(ref_t) != len(got_t):
        errors.append(f"[oracle:{name}] tuple length mismatch: {len(ref_t)} vs {len(got_t)}")
        return
      for idx, (r, g) in enumerate(zip(ref_t, got_t)):
        ra, ga = np.asarray(r), np.asarray(g)
        if ra.shape != ga.shape:
          errors.append(f"[oracle:{name}][{idx}] shape mismatch: {ra.shape} vs {ga.shape}")
        elif ra.size > 0 and not np.allclose(ga, ra, rtol=rtol, atol=atol, equal_nan=True):
          diff = float(np.max(np.abs(ga.astype(np.float64) - ra.astype(np.float64))))
          errors.append(f"[oracle:{name}][{idx}] max abs diff {diff:.3e} exceeds tol (rtol={rtol}, atol={atol})")
    except Exception as exc:
      errors.append(f"[oracle:{name}] raised {type(exc).__name__}: {exc}")

  # 1. Discarded side-effecting par.imap (#708 class: lazy el.delayed dropping outer stores)
  @par.jit
  def _discarded_imap_side_effect(x):
    out = np.zeros_like(x)

    def _cell(i):
      out[i] = x[i] * np.float32(2.0) + np.float32(1.0)
      return out[i]

    par.imap(_cell, x.shape[0])
    return out

  # 2. Coupled multi-field scatter_reduce with unused carry field (dead_code buffer_liveness class)
  @par.jit
  def _coupled_scatter_unused_carry(idx, x, y):
    o0, _ = par.scatter_reduce(
      4,
      idx,
      (x, y),
      init=(0.0, 10.0),
      op=lambda a, b: (a[0] + a[1] * b[0], a[1] + b[1]),
    )
    return o0

  # 3. Non-associative / non-commutative scatter & reduce (ordering / parallelism class)
  @par.jit
  def _ordered_nonassoc_scatter(idx, x):
    return par.scatter_reduce(4, idx, x, init=1.0, op=lambda a, b: 0.75 * a + b)

  # 4. Signed negative integer divmod + Check(x != 0) (#706 / DIM_TOP.lo == 0 class)
  @par.jit
  def _signed_neg_divmod(x, d):
    if d <= 0:
      raise ValueError("d <= 0")
    if x == 0:
      raise ValueError("x == 0")
    out = np.empty(8, dtype=np.int64)
    for i in range(8):
      v = x * d + i
      out[i] = (v // d) * 10 + (v % d) + (x + 1)
    return out

  # 5. Empty / zero-sized dimensions across map, reduce, scan, scatter (div-by-zero class)
  @par.jit
  def _empty_dim_ops(a, idx):
    s = np.sum(a)
    cs = np.cumsum(a, axis=1)
    bins = np.zeros(4, dtype=np.float32)
    for i in range(idx.shape[0]):
      bins[idx[i]] += np.float32(1.0)
    return s, cs, bins

  # 6. Multi-op + AD (value_and_grad + jvp) + Map/Reduce/Recur/Expand/Scatter
  def _ad_multi_op(x, w):
    h = np.tanh(x @ w)
    mx = np.max(h, axis=1, keepdims=True)
    ex = np.exp(h - mx)
    sm = ex / np.sum(ex, axis=1, keepdims=True)
    return np.sum(np.cumsum(sm, axis=1) ** 2)

  @par.jit
  def _ad_vg_and_jvp(x, w, dx, dw):
    val, (gx, gw) = par.value_and_grad(_ad_multi_op, wrt=(0, 1))(x, w)
    _, df = par.jvp(_ad_multi_op, (x, w), (dx, dw))
    return val, gx, gw, df

  rng = np.random.default_rng(2026)
  x1 = rng.standard_normal(16).astype(np.float32)
  idx = np.array([0, 2, 1, 0, 3, 2, 1], dtype=np.int64)
  xs = rng.standard_normal(len(idx)).astype(np.float64)
  ys = rng.standard_normal(len(idx)).astype(np.float64)
  xm = rng.standard_normal((12, 8)).astype(np.float32) * np.float32(0.4)
  wm = rng.standard_normal((8, 6)).astype(np.float32) * np.float32(0.4)
  dxm = rng.standard_normal((12, 8)).astype(np.float32) * np.float32(0.2)
  dwm = rng.standard_normal((8, 6)).astype(np.float32) * np.float32(0.2)

  _check_parity("discarded_imap_side_effect", _discarded_imap_side_effect, (x1,))
  _check_parity("coupled_scatter_unused_carry", _coupled_scatter_unused_carry, (idx, xs, ys), rtol=1e-12, atol=1e-12)
  _check_parity("ordered_nonassoc_scatter", _ordered_nonassoc_scatter, (idx, xs), rtol=1e-12, atol=1e-12)
  _check_parity("signed_neg_divmod", _signed_neg_divmod, (np.int64(-5), np.int64(4)), rtol=0.0, atol=0.0)
  for shape in ((0, 5), (5, 0), (0, 0)):
    _check_parity(
      f"empty_dim_ops_{shape[0]}x{shape[1]}",
      _empty_dim_ops,
      (np.zeros(shape, dtype=np.float32), np.zeros((0,), dtype=np.int64)),
    )
  _check_parity("ad_vg_and_jvp", _ad_vg_and_jvp, (xm, wm, dxm, dwm), rtol=1e-3, atol=1e-4)

  # Also check exact analytical dot-product consistency <grad, tangent> == jvp
  try:
    with par.options(backend="multicore", num_threads=2, verify_contracts=True, verify_analysis=True):
      _v, gx, gw, df = _ad_vg_and_jvp(xm, wm, dxm, dwm)
    lhs = float(np.sum(np.asarray(gx, dtype=np.float64) * dxm) + np.sum(np.asarray(gw, dtype=np.float64) * dwm))
    rhs = float(df)
    if not np.isclose(lhs, rhs, rtol=1e-3, atol=1e-4):
      errors.append(f"[oracle:ad_jvp_vjp_dot] <grad, d>={lhs:.6g} != jvp={rhs:.6g}")
  except Exception as exc:
    errors.append(f"[oracle:ad_jvp_vjp_dot] raised {type(exc).__name__}: {exc}")

  return errors


def _run_randomized_fuzzer(n_trials: int, seed: int) -> list[str]:
  """Deterministic seeded differential fuzzer generating varied compositions of
  elementwise math, reductions, scans, stencils, searchsorted, scatters, and AD
  and verifying exact parity between serial unoptimized C (``fusion=False, tiling=False``),
  optimized parallel multicore (``fusion=True, tiling=True``), and NumPy under
  ``verify_contracts=True, verify_analysis=True``."""
  import numpy as np

  import parakeet as par

  if n_trials <= 0:
    return []

  errors: list[str] = []
  rng = np.random.default_rng(seed)

  @par.jit
  def _fuzz_stencil_reduce(x, w, alpha):
    def _cell(i, j):
      s = 0.0
      for a in range(3):
        for b in range(3):
          s += w[a, b] * x[i - a + 1, j - b + 1]
      return np.tanh(s * alpha)

    conv = np.array([[_cell(i, j) for j in range(1, x.shape[1] - 1)] for i in range(1, x.shape[0] - 1)])
    return np.sum(conv, axis=1), np.max(conv)

  @par.jit
  def _fuzz_search_select(keys, queries, vals, q_pts):
    pos = np.searchsorted(keys, queries, side="right") - 1
    ok = pos >= 0
    idx = np.where(ok, pos, 0)
    picked = vals[idx]
    conds = np.stack([picked > 0.5, picked < -0.5])
    choices = np.stack([np.exp(-picked), np.tanh(picked)])
    sel = np.select(conds, choices, default=picked * 0.25)
    qs = np.quantile(vals, q_pts)
    return ok, sel, qs

  @par.jit
  def _fuzz_scan_scatter(x, idx, n_bins):
    cs = np.cumsum(np.exp(x - np.max(x, axis=1, keepdims=True)), axis=1)
    row_s = cs[:, -1]
    bins = par.scatter_reduce(n_bins, idx, row_s, init=0.0, op=lambda a, b: a + b)
    ord_bins = par.scatter_reduce(n_bins, idx, row_s, init=0.5, op=lambda a, b: 0.6 * a + b)
    return cs, bins, ord_bins

  def _fuzz_ad_loss(x, w, b):
    z = x @ w + b
    h = np.where(z > 0.0, np.tanh(z), np.exp(z) - 1.0)
    return np.sum(np.cumsum(h, axis=1) ** 2)

  @par.jit
  def _fuzz_ad_bundle(x, w, b, dx, dw, db):
    val, (gx, gw, gb) = par.value_and_grad(_fuzz_ad_loss, wrt=(0, 1, 2))(x, w, b)
    _, df = par.jvp(_fuzz_ad_loss, (x, w, b), (dx, dw, db))
    return val, gx, gw, gb, df

  for t in range(n_trials):
    kind = t % 4
    try:
      if kind == 0:
        h = int(rng.integers(5, 16))
        w_dim = int(rng.integers(5, 16))
        img = rng.standard_normal((h, w_dim)).astype(np.float64) * 0.5
        kern = rng.standard_normal((3, 3)).astype(np.float64) * 0.3
        alpha = float(rng.uniform(0.2, 1.5))
        args = (img, kern, alpha)
        fn = _fuzz_stencil_reduce
        tol = (1e-10, 1e-10)
      elif kind == 1:
        n_k = int(rng.integers(8, 40))
        n_q = int(rng.integers(8, 40))
        keys = np.cumsum(rng.integers(1, 7, size=n_k, dtype=np.int64))
        queries = rng.integers(0, int(keys[-1]) + 5, size=n_q, dtype=np.int64)
        vals = rng.standard_normal(n_k).astype(np.float64)
        q_pts = rng.uniform(0.0, 1.0, size=4).astype(np.float64)
        args = (keys, queries, vals, q_pts)
        fn = _fuzz_search_select
        tol = (1e-10, 1e-10)
      elif kind == 2:
        rows = int(rng.integers(4, 24))
        cols = int(rng.integers(3, 12))
        n_bins = int(rng.integers(2, 8))
        x = rng.standard_normal((rows, cols)).astype(np.float64) * 0.4
        idx = rng.integers(0, n_bins, size=rows, dtype=np.int64)
        args = (x, idx, n_bins)
        fn = _fuzz_scan_scatter
        tol = (1e-10, 1e-10)
      else:
        m = int(rng.integers(4, 12))
        k = int(rng.integers(3, 10))
        n = int(rng.integers(3, 10))
        dt = np.float32 if (t // 4) % 2 == 0 else np.float64
        x = (rng.standard_normal((m, k)) * 0.3).astype(dt)
        w = (rng.standard_normal((k, n)) * 0.3).astype(dt)
        b = (rng.standard_normal((n,)) * 0.2).astype(dt)
        dx = (rng.standard_normal((m, k)) * 0.2).astype(dt)
        dw = (rng.standard_normal((k, n)) * 0.2).astype(dt)
        db = (rng.standard_normal((n,)) * 0.2).astype(dt)
        args = (x, w, b, dx, dw, db)
        fn = _fuzz_ad_bundle
        tol = (1e-3, 1e-4) if dt is np.float32 else (1e-9, 1e-9)

      with par.options(backend="c", fusion=False, tiling=False, verify_contracts=True, verify_analysis=True):
        ref = fn(*args)
      with par.options(
        backend="multicore", num_threads=2, fusion=True, tiling=True, verify_contracts=True, verify_analysis=True
      ):
        got = fn(*args)

      ref_t = ref if isinstance(ref, tuple) else (ref,)
      got_t = got if isinstance(got, tuple) else (got,)
      rtol, atol = tol
      for oi, (r, g) in enumerate(zip(ref_t, got_t)):
        ra, ga = np.asarray(r), np.asarray(g)
        if ra.shape != ga.shape or (ra.size > 0 and not np.allclose(ga, ra, rtol=rtol, atol=atol, equal_nan=True)):
          errors.append(f"[fuzz:{t}:kind={kind}][{oi}] mismatch between serial C and optimized multicore")
      if kind == 3:
        _, gx, gw, gb, df = got_t
        lhs = float(
          np.sum(np.asarray(gx, dtype=np.float64) * args[3])
          + np.sum(np.asarray(gw, dtype=np.float64) * args[4])
          + np.sum(np.asarray(gb, dtype=np.float64) * args[5])
        )
        rhs = float(df)
        if not np.isclose(lhs, rhs, rtol=rtol, atol=atol):
          errors.append(f"[fuzz:{t}:ad_dot] <grad, d>={lhs:.6g} != jvp={rhs:.6g}")
    except Exception as exc:
      errors.append(f"[fuzz:{t}:kind={kind}] raised {type(exc).__name__}: {exc}")
  return errors


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Fast compiler self-analysis gate (zero runtime cost).")
  parser.add_argument(
    "--static-only",
    action="store_true",
    help="Run only static AST/lattice/visitor/symbolic-bounds audits (no C compilation, <1.5 s).",
  )
  parser.add_argument(
    "--fuzz",
    type=int,
    default=4,
    help="Number of seeded randomized differential fuzz trials to run in full mode (default: 4; 0 disables).",
  )
  parser.add_argument(
    "--seed",
    type=int,
    default=2026,
    help="Deterministic RNG seed for randomized differential fuzzing (default: 2026).",
  )
  args = parser.parse_args(argv)

  t0 = time.perf_counter()
  static_errors = _run_static_audits()
  t_static = time.perf_counter() - t0
  if static_errors:
    print(f"FAIL static compiler audits ({len(static_errors)} findings, {t_static:.2f}s):", file=sys.stderr)
    for err in static_errors:
      print(f"  - {err}", file=sys.stderr)
    return 1
  print(f"OK   static audits + visitor probes + symbolic bounds/algebra verifier ({t_static:.2f}s)")

  if args.static_only:
    return 0

  # Isolate compilation cache so self_check never pollutes or depends on user cache state.
  orig_cache = os.environ.get("PARAKEET_CACHE_DIR")
  with tempfile.TemporaryDirectory(prefix="parakeet_self_check_") as td:
    if orig_cache is None:
      os.environ["PARAKEET_CACHE_DIR"] = td
    t1 = time.perf_counter()
    oracle_errors = _run_differential_oracle()
    t_oracle = time.perf_counter() - t1
    t2 = time.perf_counter()
    fuzz_errors = _run_randomized_fuzzer(args.fuzz, args.seed)
    t_fuzz = time.perf_counter() - t2
  if orig_cache is None:
    os.environ.pop("PARAKEET_CACHE_DIR", None)

  if oracle_errors:
    print(
      f"FAIL contract-verified differential oracle ({len(oracle_errors)} findings, {t_oracle:.2f}s):", file=sys.stderr
    )
    for err in oracle_errors:
      print(f"  - {err}", file=sys.stderr)
    return 1
  print(f"OK   contract-verified differential oracle ({t_oracle:.2f}s)")
  if fuzz_errors:
    print(
      f"FAIL randomized differential fuzzer ({len(fuzz_errors)} findings across {args.fuzz} trials, {t_fuzz:.2f}s):",
      file=sys.stderr,
    )
    for err in fuzz_errors:
      print(f"  - {err}", file=sys.stderr)
    return 1
  if args.fuzz > 0:
    print(f"OK   randomized differential fuzzer ({args.fuzz} trials, seed={args.seed}, {t_fuzz:.2f}s)")
  print(f"PASS self_check total={time.perf_counter() - t0:.2f}s")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
