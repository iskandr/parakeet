"""Tests for general column-reduction interchange and row-partitioned CPU reduction."""

from __future__ import annotations

import numpy as np

import parakeet as par


def _custom_assoc_comm(a, b):
  return a + b + np.float32(0.001) * a * b


def _custom_noncomm(a, b):
  return np.float32(0.5) * a + b


def test_interchange_matches_direct_fold_value_load_and_row_splits():
  """1-D axis-0 reductions whose Load sits directly in Fold.value (empty red.body)
  must trigger row-major interchange and row-split parallel accumulation on multicore."""

  @par.jit
  def col_sum(x):
    return np.sum(x, axis=0)

  rng = np.random.default_rng(1)
  x = rng.standard_normal((1024, 384)).astype(np.float32)

  with par.options(backend="multicore", verify=True):
    spec = col_sum.specialize(x)
    assert "part_acc" in spec.module.source, "Expected row-split parallel partition buffer"
    got = col_sum(x)
  np.testing.assert_allclose(got, x.sum(axis=0), rtol=1e-4, atol=1e-4)


def test_interchange_allows_broadcast_reduction_axis_load_and_multi_fold():
  """Multi-fold LayerNorm-style column reductions with a broadcast load along the
  reduction axes (e.g. rstd[b, t] with map_stride=0, reduce_stride=1) must still
  interchange and row-split across all cores."""

  @par.jit
  def ln_grads(dy, x, mu, rstd):
    xhat = (x - mu[:, :, None]) * rstd[:, :, None]
    return np.sum(dy, axis=(0, 1)), np.sum(dy * xhat, axis=(0, 1))

  rng = np.random.default_rng(2)
  dy = rng.standard_normal((16, 64, 384)).astype(np.float32)
  x = rng.standard_normal((16, 64, 384)).astype(np.float32)
  mu = x.mean(axis=-1)
  rstd = np.float32(1.0) / np.sqrt(x.var(axis=-1) + np.float32(1e-5))

  with par.options(backend="multicore", verify=True):
    spec = ln_grads.specialize(dy, x, mu, rstd)
    assert "part_acc" in spec.module.source
    db, dg = ln_grads(dy, x, mu, rstd)
  xhat_ref = (x - mu[:, :, None]) * rstd[:, :, None]
  np.testing.assert_allclose(db, dy.sum(axis=(0, 1)), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(dg, (dy * xhat_ref).sum(axis=(0, 1)), rtol=1e-4, atol=1e-4)


def test_row_split_interchange_supports_arbitrary_associative_commutative_combiners():
  """Row-partitioned interchange uses the analyzed fold combiner (both seeded and
  unseeded user-defined payloads), never a hardcoded operator allowlist."""

  @par.jit
  def custom_seeded(x):
    return par.reduce(_custom_assoc_comm, x, axis=0, init=np.float32(0.0))

  @par.jit
  def custom_unseeded(x):
    return par.reduce(_custom_assoc_comm, x, axis=0)

  @par.jit
  def col_max_unseeded(x):
    return np.max(x, axis=0)

  rng = np.random.default_rng(3)
  x = (rng.standard_normal((512, 137)) * 0.05).astype(np.float32)

  for fn in (custom_seeded, custom_unseeded, col_max_unseeded):
    with par.options(backend="c", tiling=False, verify=True):
      ref = fn(x)
    with par.options(backend="multicore", verify=True):
      spec = fn.specialize(x)
      assert "part_acc" in spec.module.source, f"Expected row-split path for {fn.fn.__name__}"
      got = fn(x)
    np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_noncommutative_combiner_declines_interchange_and_matches_sequential():
  """Order-sensitive combiners must NOT be interchanged or reordered across row partitions."""

  @par.jit
  def noncomm_col(x):
    return par.reduce(_custom_noncomm, x, axis=0, init=np.float32(1.0))

  rng = np.random.default_rng(4)
  x = rng.standard_normal((256, 64)).astype(np.float32)

  with par.options(backend="c", tiling=False, verify=True):
    ref = noncomm_col(x)
  with par.options(backend="multicore", verify=True):
    spec = noncomm_col.specialize(x)
    assert "part_acc" not in spec.module.source
    got = noncomm_col(x)
  np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_row_split_interchange_edge_shapes():
  """Verify edge shapes: empty rows, tiny rows (col-tile fallback), non-multiple-of-16 cols,
  and wide columns exceeding the row-split column cap."""

  @par.jit
  def col_sum(x):
    return np.sum(x, axis=0)

  rng = np.random.default_rng(5)
  for shape in ((0, 64), (8, 384), (256, 37), (64, 20000)):
    x = rng.standard_normal(shape).astype(np.float32)
    with par.options(backend="multicore", verify=True):
      got = col_sum(x)
    np.testing.assert_allclose(got, x.sum(axis=0), rtol=1e-4, atol=1e-4)


def test_row_split_interchange_preserves_non_identity_initial():
  """Non-identity ``initial`` values must be applied once, not once per row partition."""

  @par.jit
  def col_sum_init(x):
    return np.sum(x, axis=0, initial=10.0)

  @par.jit
  def custom_init(x):
    return par.reduce(_custom_assoc_comm, x, axis=0, init=np.float32(2.5))

  rng = np.random.default_rng(6)
  x = (rng.standard_normal((256, 64)) * 0.05).astype(np.float32)
  with par.options(backend="multicore", verify=True):
    spec = col_sum_init.specialize(x)
    assert "part_acc" in spec.module.source
    got_sum = col_sum_init(x)
    got_custom = custom_init(x)
  with par.options(backend="c", tiling=False, verify=True):
    ref_custom = custom_init(x)
  np.testing.assert_allclose(got_sum, x.sum(axis=0, initial=10.0), rtol=1e-4, atol=1e-4)
  np.testing.assert_allclose(got_custom, ref_custom, rtol=1e-4, atol=1e-4)
