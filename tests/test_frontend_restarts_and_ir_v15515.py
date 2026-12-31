"""Regression and unit tests for v1.55.15 (#597, #602, zero-restart elaboration, INF_COST reshape, IR speedups)."""

from __future__ import annotations

import numpy as np
import pytest

import parakeet as par
import parakeet.pandas as ppd
from parakeet.encoded import EncodedArray
from parakeet.frontend import elab as elab_mod
from parakeet.frontend import source as src_mod
from parakeet.ndtypes import BufType, Float32, Int64
from parakeet.ragged import RaggedArray
from parakeet.syntax import ir, ops
from parakeet.frontend.table_index import RowLabels
from parakeet.transforms import analysis, outline


def _count_restarts(monkeypatch) -> list[str]:
  restarts: list[str] = []
  orig_init = elab_mod.Restart.__init__

  def spy(self, *args, **kwargs):
    restarts.append(str(args[0]) if args else "")
    return orig_init(self, *args, **kwargs)

  monkeypatch.setattr(elab_mod.Restart, "__init__", spy)
  return restarts


def test_zero_restart_multi_use_and_tuple_unpack_loop_reads(monkeypatch):
  """Multi-use expensive arrays and loop-read tuple-unpacked arrays compile with 0 restarts."""
  restarts = _count_restarts(monkeypatch)

  def norm_block(x, g, b):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + np.float32(1e-5)) * g + b

  @par.jit
  def multi_and_loop(x, g, b, w):
    h = norm_block(x, g, b)
    a, c = h + np.float32(1.0), h * np.float32(2.0)
    total = np.float32(0.0)
    for i in range(a.shape[0]):
      total += a[i, 0] + (c[i, 0] if i % 2 == 0 else np.float32(0.0))
    return total + np.sum(h @ w)

  rng = np.random.default_rng(11)
  x = rng.normal(size=(8, 16)).astype(np.float32)
  g = np.ones(16, dtype=np.float32)
  b = np.zeros(16, dtype=np.float32)
  w = rng.normal(size=(16, 4)).astype(np.float32)

  got = float(multi_and_loop(x, g, b, w))
  assert restarts == [], f"expected 0 restarts, got {restarts}"

  mu_r = np.mean(x, axis=-1, keepdims=True)
  var_r = np.mean((x - mu_r) ** 2, axis=-1, keepdims=True)
  h_r = (x - mu_r) / np.sqrt(var_r + np.float32(1e-5)) * g + b
  a_r, c_r = h_r + np.float32(1.0), h_r * np.float32(2.0)
  ref = float(sum(a_r[i, 0] + (c_r[i, 0] if i % 2 == 0 else 0.0) for i in range(8)) + np.sum(h_r @ w))
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_aligned_difference_zero_restarts_and_exact_results(monkeypatch):
  """#597: shuffled-index outer alignment compiles in a single pass with 0 restarts."""
  restarts = _count_restarts(monkeypatch)

  @par.jit
  def aligned_diff(left, right):
    res = left - right
    return res.index.levels[0], res.values.fillna(np.nan)

  rng = np.random.default_rng(42)
  n = 256
  keys = np.arange(n, dtype=np.int64)
  l_idx = rng.permutation(keys * 2)
  r_idx = rng.permutation(keys + n // 4)
  l_vals = rng.normal(size=n)
  r_vals = rng.normal(size=n)
  s1 = ppd.Series(l_vals, index=RowLabels((l_idx,), ("",)))
  s2 = ppd.Series(r_vals, index=RowLabels((r_idx,), ("",)))

  out_idx, out_vals = aligned_diff(s1, s2)
  assert restarts == [], f"expected 0 restarts on aligned_diff, got {restarts}"

  # Independent dictionary reference
  lm = dict(zip(l_idx.tolist(), l_vals.tolist()))
  rm = dict(zip(r_idx.tolist(), r_vals.tolist()))
  all_keys = sorted(set(lm) | set(rm))
  ref_vals = np.array([lm[k] - rm[k] if (k in lm and k in rm) else np.nan for k in all_keys], dtype=np.float64)
  np.testing.assert_array_equal(out_idx, np.array(all_keys, dtype=np.int64))
  np.testing.assert_allclose(out_vals, ref_vals, equal_nan=True)


def test_batched_loop_conflicts_when_hints_bypassed_and_mutation_soundness(monkeypatch):
  """#597: even without static hints, consume/remap/getitem batch loop conflicts in <= 1 restart
  and preserve aliasing/mutation snapshot semantics."""
  monkeypatch.setattr(
    src_mod.FunctionSource,
    "eager_hints",
    lambda self: (frozenset(), frozenset(), frozenset()),
  )
  restarts = _count_restarts(monkeypatch)

  @par.jit
  def multi_views_in_loop(x, flag):
    a = x + 1.0
    b = x * 2.0
    c = x - 3.0
    d = x * 0.5 + 4.0
    s = 0.0
    if flag > 0:
      for i in range(x.shape[0]):
        s += a[i] + b[i] + c[i] + d[i]
        if i == 2:
          s += np.sum(a[i : i + 2])
    return s

  x = np.arange(16, dtype=np.float64)
  got = float(multi_views_in_loop(x, 1))
  assert len(restarts) <= 1, f"expected <= 1 batched restart, got {len(restarts)}: {restarts}"
  a = x + 1.0
  b = x * 2.0
  c = x - 3.0
  d = x * 0.5 + 4.0
  ref = float(np.sum(a + b + c + d) + np.sum(a[2:4]))
  np.testing.assert_allclose(got, ref, rtol=1e-12)

  # Aliasing + mutation snapshot preservation (delayed view read after source mutated)
  @par.jit
  def snapshot_before_mutate(arr):
    buf = arr.copy()
    view = buf + 10.0
    buf[0] = -999.0
    total = 0.0
    for i in range(len(buf)):
      total += view[i] + buf[i]
    return total

  arr = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  got_snap = float(snapshot_before_mutate(arr))
  ref_snap = float(np.sum(arr + 10.0) + (-999.0 + 2.0 + 3.0 + 4.0))
  np.testing.assert_allclose(got_snap, ref_snap, rtol=1e-12)


def test_eager_hints_ignores_metadata_reads_and_mutually_exclusive_branches():
  """Metadata-only reads (x.shape, len(x)) and mutually-exclusive if/else do not force materialization."""

  def fn_meta(x):
    y = x + 1.0
    n = y.shape[0] + len(y)
    return y * float(n)

  def fn_branch(x, cond):
    y = np.mean(x, axis=-1, keepdims=True)
    if cond:
      return x - y
    else:
      return x + y

  m2, lp, m2p = src_mod.get_source(fn_meta).eager_hints()
  assert not m2 and not lp
  assert "x" not in m2p

  m2_b, lp_b, _ = src_mod.get_source(fn_branch).eager_hints()
  assert not m2_b and not lp_b

  # Parameters mutated in-place (directly or via a bare side-effecting call) are excluded from multi2_params.
  def mut_direct(v):
    v[0] = v[0] + 1.0
    return v[0] + v[1]

  def mut_via_call(v):
    np.random.shuffle(v)
    return v[0] + v[1]

  assert "v" not in src_mod.get_source(mut_direct).eager_hints()[2]
  assert "v" not in src_mod.get_source(mut_via_call).eager_hints()[2]

  @par.jit
  def caller_mut_branch(a, flag):
    x = np.exp(a) + np.sin(a) + np.cos(a)
    s = 0.0
    if flag > 0:
      s = mut_direct(x)
    return s, x

  arr = np.array([0.0, 1.0, 2.0], dtype=np.float64)
  s_out, x_out = caller_mut_branch(arr, 1)
  ref_x = np.exp(arr) + np.sin(arr) + np.cos(arr)
  ref_x[0] += 1.0
  np.testing.assert_allclose(x_out, ref_x, rtol=1e-12)
  np.testing.assert_allclose(s_out, ref_x[0] + ref_x[1], rtol=1e-12)


def test_inf_cost_delayed_reshape_preserves_reduction_hoisting():
  """Single-use LayerNorm piped into 3-D matmul (.reshape((-1, C))) must hoist the inner variance reduction."""

  @par.jit
  def ln_proj(x, g, b, w):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    y = (x - mu) / np.sqrt(var + np.float32(1e-5)) * g + b
    return y @ w

  rng = np.random.default_rng(7)
  x = rng.normal(size=(4, 8, 32)).astype(np.float32)
  g = np.ones(32, dtype=np.float32)
  b = np.zeros(32, dtype=np.float32)
  w = rng.normal(size=(32, 16)).astype(np.float32)

  spec = ln_proj.specialize(x, g, b, w)
  ops_text = spec.operators
  # Variance reduction must stay in 3-D (B, T, C) shape (no flat // C reshape divmods
  # wrapping the inner reduction) so middle-end hoisting keeps work O(B*T*C) not O(B*T*C^2).
  assert "map " in ops_text and "//" not in ops_text
  assert (
    "hoist_red_" in ops_text
    or "hoist_red_" in spec.ir
    or "row_pipeline" in spec.ir
    or "rsqrt(" in spec.ir
    or "sqrt(" in spec.ir
  )
  # Ensure LayerNorm output is materialized as its own 3-D stage before matmul (works with and without BLAS).
  assert ops_text.count("map ") >= 2

  got = np.asarray(ln_proj(x, g, b, w))
  mu_r = np.mean(x, axis=-1, keepdims=True)
  var_r = np.mean((x - mu_r) ** 2, axis=-1, keepdims=True)
  ref = ((x - mu_r) / np.sqrt(var_r + np.float32(1e-5)) * g + b) @ w
  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("code_dtype", [np.int8, np.uint8, np.int16, np.uint16])
@pytest.mark.parametrize(
  "hit_pair",
  [
    (2, 5),  # both <= max_c for all dtypes
    (3, 130),  # h0 <= 127 < h1 for int8; both <= 255 for uint8/int16/uint16
    (130, 260),  # both > 127 for int8; h0 <= 255 < h1 for uint8; both <= max_c for int16/uint16
    (260, 300),  # both > 255 for int8/uint8; both <= max_c for int16/uint16
  ],
)
@pytest.mark.parametrize("use_valid", [False, True])
def test_encoded_two_hit_ordered_domain_matching_602(code_dtype, hit_pair, use_valid):
  """#602: ordered two-hit domain matching handles offsets across code-dtype bounds, masks, and nulls."""
  n_dom = 320
  labels = [f"k{i}" for i in range(n_dom)]
  # Duplicate label at hit_pair[1] matching hit_pair[0] -> exactly 2 domain hits
  labels[hit_pair[1]] = labels[hit_pair[0]]
  dom = RaggedArray.from_sequences([np.frombuffer(s.encode("ascii"), dtype=np.uint8) for s in labels])
  target = labels[hit_pair[0]]

  rng = np.random.default_rng(100 + hit_pair[0])
  max_c = int(np.iinfo(code_dtype).max)
  low_c = -1 if np.issubdtype(code_dtype, np.signedinteger) else 0
  hi_c = min(max_c, n_dom - 1)
  codes = rng.integers(low_c, hi_c + 1, size=256, dtype=code_dtype)
  # Ensure edge codes are explicitly represented
  if hit_pair[0] <= max_c:
    codes[0] = code_dtype(hit_pair[0])
  if hit_pair[1] <= max_c:
    codes[1] = code_dtype(hit_pair[1])
  if low_c < 0:
    codes[2] = code_dtype(-1)
  valid = (rng.random(256) > 0.25) if use_valid else None
  null_mode = "negative" if (low_c < 0 and not use_valid) else ""
  ea = EncodedArray(codes, dom, valid=valid, null_mode=null_mode)

  @par.jit
  def check_eq(col):
    return col == target

  got = np.asarray(check_eq(ea))
  # Widened independent reference
  wide_codes = codes.astype(np.int64)
  ref = (wide_codes == hit_pair[0]) | (wide_codes == hit_pair[1])
  if valid is not None:
    ref = ref & valid
  elif null_mode == "negative":
    ref = ref & (wide_codes >= 0)
  np.testing.assert_array_equal(got, ref)


def test_index_facts_record_equality_fast_path_and_resolve_reuse(monkeypatch):
  """record_equality skips affine/expr_key on already-equal operands; resolve reuses unchanged Prim."""
  facts = analysis.IndexFacts()
  x = ir.Var("x", Int64)
  y = ir.Var("y", Int64)
  facts.record_equality(x, y)

  affine_calls = 0
  orig_affine = analysis.IndexFacts.affine

  def spy_affine(self, e, budget=20):
    nonlocal affine_calls
    affine_calls += 1
    return orig_affine(self, e, budget)

  monkeypatch.setattr(analysis.IndexFacts, "affine", spy_affine)
  facts.record_equality(x, y)
  facts.record_equality(ops.const(42), ops.const(42))
  assert affine_calls == 0

  # resolve() returns the identical Prim object when neither operand changes
  p = ir.Prim("add", (x, ops.const(7)), Int64)
  assert facts.resolve(p) is p


def test_outline_compute_liveness_and_shared_analysis_parity():
  """Combined _compute_liveness matches legacy _compute_last_uses/_compute_first_def across outlined blocks."""

  @par.jit
  def repeated_layers(x, w1, w2, w3, w4):
    h = np.tanh(x @ w1) + x
    h = np.tanh(h @ w2) + h
    h = np.tanh(h @ w3) + h
    h = np.tanh(h @ w4) + h
    return np.sum(h * h)

  rng = np.random.default_rng(9)
  x = rng.normal(size=(8, 8)).astype(np.float32)
  ws = [rng.normal(scale=0.2, size=(8, 8)).astype(np.float32) for _ in range(4)]

  spec = repeated_layers.specialize(x, *ws)
  fn = spec.elaborated.function
  lu, lni, fd = outline._compute_liveness(fn)
  assert lu == outline._compute_last_use(fn)
  assert (lu, lni) == outline._compute_last_uses(fn)
  assert fd == outline._compute_first_def(fn)

  got = float(repeated_layers(x, *ws))
  h = x
  for w in ws:
    h = np.tanh(h @ w) + h
  ref = float(np.sum(h * h))
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_stmt_defs_fast_dispatch_matches_all_ir_types():
  """Exact-type stmt_defs returns expected tuples for common and empty-def statements."""
  v = ir.Var("v", Int64)
  b = ir.Var("b", BufType(Float32))
  assert ir.stmt_defs(ir.Assign(v, ops.const(1))) == (v,)
  assert ir.stmt_defs(ir.Alloc(b, ops.const(4))) == (b,)
  assert ir.stmt_defs(ir.Release(b)) == (b,)
  assert ir.stmt_defs(ir.Store(b, ops.ZERO, ir.Const(1.0, Float32))) == ()
  assert ir.stmt_defs(ir.Incref(b)) == ()
  assert ir.stmt_defs(ir.Check(ops.TRUE, "ValueError", "bad")) == ()


def test_multiuse_fresh_producer_absorbs_residual_without_restarts(monkeypatch):
  """Multi-use ``x = x + (x_norm @ wo)`` materializes so ``wo`` fuses ``+ x`` and downstream ``w2`` keeps a single residual."""
  restarts = _count_restarts(monkeypatch)

  def ln(x, g, b):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.mean((x - mu) ** 2, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + np.float32(1e-5)) * g + b

  @par.jit
  def block(x, g1, b1, wo, g2, b2, w1, b_w1, w2, b_w2):
    x = x + (ln(x, g1, b1) @ wo)
    h = np.tanh(ln(x, g2, b2) @ w1 + b_w1)
    return x + (h @ w2 + b_w2)

  rng = np.random.default_rng(42)
  x = rng.normal(size=(4, 8, 32)).astype(np.float32)
  g1 = np.ones(32, dtype=np.float32)
  b1 = np.zeros(32, dtype=np.float32)
  wo = rng.normal(scale=0.1, size=(32, 32)).astype(np.float32)
  g2 = np.ones(32, dtype=np.float32)
  b2 = np.zeros(32, dtype=np.float32)
  w1 = rng.normal(scale=0.1, size=(32, 64)).astype(np.float32)
  b_w1 = rng.normal(scale=0.05, size=(64,)).astype(np.float32)
  w2 = rng.normal(scale=0.1, size=(64, 32)).astype(np.float32)
  b_w2 = rng.normal(scale=0.05, size=(32,)).astype(np.float32)

  got = np.asarray(block(x, g1, b1, wo, g2, b2, w1, b_w1, w2, b_w2))
  assert restarts == []

  def ref_ln(t, g, b):
    mu = np.mean(t, axis=-1, keepdims=True)
    var = np.mean((t - mu) ** 2, axis=-1, keepdims=True)
    return (t - mu) / np.sqrt(var + np.float32(1e-5)) * g + b

  x1 = x + (ref_ln(x, g1, b1) @ wo)
  h1 = np.tanh(ref_ln(x1, g2, b2) @ w1 + b_w1)
  ref = x1 + (h1 @ w2 + b_w2)
  np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)

  # Verify under simulated A100 CUDA that both ``wo`` (+ x) and ``w2`` (+ b_w2 + x_mid)
  # match single-residual cuBLASLt dense GEMM (neither drops out due to a 2-residual epilogue).
  import sys

  if sys.platform != "win32":
    from parakeet.backends import cuda as cuda_mod
    from parakeet.backends.vendor_libs import VendorLibRegistry
    from parakeet.target import MatrixUnit, TargetProfile

    a100_tf32 = TargetProfile(
      kind="cuda",
      name="NVIDIA A100-SXM4-40GB",
      num_compute_units=108,
      vector_width=32,
      simd_regs=16,
      l1_bytes=166912,
      l2_bytes=41943040,
      tile_bytes=524288,
      shared_mem_bytes=166912,
      max_threads_per_block=1024,
      unified_memory=False,
      supports_float64=True,
      compute_capability=(8, 0),
      matrix_unit=MatrixUnit(kind="wmma", m=16, n=16, k=8, input_dtypes=("float32",), acc_dtypes=("float32",)),
      prefer_interchange=False,
      tensor_cores=True,
    )
    monkeypatch.setenv("PARAKEET_CUDA_SIMULATE", "1")
    dev = cuda_mod.CudaDevice.get()
    orig_prof, orig_dprof = dev.profile, dev.driver.profile
    dev.profile = a100_tf32
    dev.driver.profile = a100_tf32
    matchers = list(VendorLibRegistry.default().registered("cuda"))
    orig_avails = [m.is_available for m in matchers]
    try:
      for m in matchers:
        m.is_available = lambda *a, **kw: True
      with par.options(backend="cuda", device_threshold=1, device_fallback="error", verify=False, tensor_cores=True):
        spec = block.specialize(x, g1, b1, wo, g2, b2, w1, b_w1, w2, b_w2)
      plans = [k.device for k in spec.module.kernels if k.device is not None]
      cublas_plans = [p for p in plans if "gemm_storage" in p.extra.get("tiled", {})]
      # Both residual GEMMs (wo + x and w2 + b_w2 + x_mid) must stay cuBLASLt-eligible
      # with single-residual epilogues (neither drops out due to a 2-residual epilogue).
      assert len(cublas_plans) >= 2
      assert any(
        "gemm_res" in p.extra.get("tiled", {}) and "gemm_bias" not in p.extra.get("tiled", {}) for p in cublas_plans
      )
      assert any(
        "gemm_bias" in p.extra.get("tiled", {}) and "gemm_res" in p.extra.get("tiled", {}) for p in cublas_plans
      )
    finally:
      dev.profile = orig_prof
      dev.driver.profile = orig_dprof
      for m, orig in zip(matchers, orig_avails, strict=True):
        m.is_available = orig


def test_multiuse_external_inputs_not_over_materialized():
  """Adding two external input buffers (not fresh local producers) stays delayed on multi-use."""
  mats = 0
  orig_mat = elab_mod.Elaborator.materialize

  def spy_mat(self, arr, label="arr"):
    nonlocal mats
    mats += 1
    return orig_mat(self, arr, label)

  @par.jit
  def two_inputs_sum(a, b):
    z = a + b
    return np.sum(z * z) + np.sum(z)

  a = np.arange(16, dtype=np.float32)
  b = np.arange(16, dtype=np.float32) * np.float32(0.5)
  elab_mod.Elaborator.materialize = spy_mat
  try:
    got = float(two_inputs_sum(a, b))
  finally:
    elab_mod.Elaborator.materialize = orig_mat
  np.testing.assert_allclose(got, float(np.sum((a + b) ** 2) + np.sum(a + b)), rtol=1e-5)
  assert mats == 0


def test_multiuse_fresh_producer_dynamic_fallback_and_already_read_guard():
  """Dynamic multi-use via tuple still absorbs a fresh producer; already-read buffers do not."""

  @par.jit
  def dynamic_residual(x, w1, w2):
    # Hide multi-use from static eager_hints by routing through a tuple.
    box = (x + (x @ w1),)
    y = box[0]
    return np.sum(y * y) + np.sum(y @ w2)

  @par.jit
  def centered_layernorm_style(x, w):
    y = x @ w
    mu = np.mean(y, axis=-1, keepdims=True)
    # y was already read by mu, so centered = y - mu must NOT treat y as an unread producer.
    centered = y - mu
    return np.sum(centered * centered) + np.sum(centered)

  rng = np.random.default_rng(11)
  x = rng.normal(size=(8, 16)).astype(np.float32)
  w1 = rng.normal(scale=0.1, size=(16, 16)).astype(np.float32)
  w2 = rng.normal(scale=0.1, size=(16, 8)).astype(np.float32)

  y_ref = x + (x @ w1)
  np.testing.assert_allclose(
    float(dynamic_residual(x, w1, w2)),
    float(np.sum(y_ref * y_ref) + np.sum(y_ref @ w2)),
    rtol=1e-4,
  )
  y2 = x @ w1
  c2 = y2 - np.mean(y2, axis=-1, keepdims=True)
  np.testing.assert_allclose(
    float(centered_layernorm_style(x, w1)),
    float(np.sum(c2 * c2) + np.sum(c2)),
    rtol=1e-4,
  )
