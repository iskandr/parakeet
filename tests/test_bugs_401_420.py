"""Regression tests for #401, #402, #403, #408, #417, and #420."""

from __future__ import annotations

import datetime

import numpy as np
import pytest

import parakeet as par
import parakeet.scipy as psp
from parakeet.arrow import Table, from_arrow
from parakeet.pandas import DataFrame


# ---------------------------------------------------------------------------
# #401: Arrow import rejects duplicate column names instead of dropping data
# ---------------------------------------------------------------------------


def test_issue_401_arrow_duplicate_column_names_rejected():
  pa = pytest.importorskip("pyarrow")
  t = pa.table([pa.array([1, 2]), pa.array([3, 4])], names=["x", "x"])
  with pytest.raises(ValueError, match="duplicate column name"):
    from_arrow(t)


# ---------------------------------------------------------------------------
# #402: Arrow timestamps outside int64 nanosecond range raise OverflowError
# ---------------------------------------------------------------------------


def test_issue_402_arrow_timestamp_out_of_ns_range_raises_overflow():
  pa = pytest.importorskip("pyarrow")
  a = pa.array([datetime.datetime(2500, 1, 1)], type=pa.timestamp("s"))
  with pytest.raises(OverflowError, match="nanosecond range"):
    from_arrow(a)

  # Valid timestamps in range still import accurately, and null out-of-range slots are safe.
  b = pa.array([datetime.datetime(2024, 6, 1), None], type=pa.timestamp("s"))
  out = from_arrow(b)
  assert len(out) == 2
  assert bool(out.valid[0]) and not bool(out.valid[1])


# ---------------------------------------------------------------------------
# #403: Zero-column tables preserve row count across Arrow, pandas, AnnData
# ---------------------------------------------------------------------------


def test_issue_403_zero_column_table_preserves_row_count():
  t = Table({}, _num_rows=3)
  assert len(t) == 3

  @par.jit(backend="c")
  def compiled_len(tbl):
    return len(tbl)

  assert compiled_len(t) == 3
  assert compiled_len(DataFrame(t)) == 3

  # Dropping all columns from a non-empty table preserves row count.
  t2 = Table({"a": np.array([1, 2, 3])}).select()
  assert len(t2) == 3
  assert compiled_len(t2) == 3


def test_issue_403_arrow_zero_column_table():
  pa = pytest.importorskip("pyarrow")
  t = pa.table({"a": [1, 2, 3]}).select([])
  imported = from_arrow(t)
  assert len(imported) == 3

  # Multi-batch zero-column Arrow table also sums row counts.
  t2 = pa.concat_tables([t, t])
  assert len(from_arrow(t2)) == 6


def test_issue_403_pandas_zero_column_dataframe():
  pd = pytest.importorskip("pandas")

  @par.jit(backend="c")
  def df_len(df):
    return len(df)

  df = pd.DataFrame(index=pd.RangeIndex(3))
  assert df_len(df) == 3


def test_issue_403_anndata_zero_column_obs_var():
  ad = pytest.importorskip("anndata")

  @par.jit(backend="c")
  def obs_var_len(adata):
    return (len(adata.obs), len(adata.var))

  adata = ad.AnnData(np.ones((3, 4), dtype=np.float32))
  assert obs_var_len(adata) == (3, 4)


# ---------------------------------------------------------------------------
# #408: SciPy cdist promotes integer/uint8 inputs to float64 before subtracting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("metric", ["euclidean", "sqeuclidean", "cityblock"])
def test_issue_408_scipy_cdist_uint8_no_wrap(metric):
  @par.jit(backend="c")
  def compiled_cdist(x, y):
    return psp.spatial.distance.cdist(x, y, metric=metric)

  x = np.array([[0]], dtype=np.uint8)
  y = np.array([[20]], dtype=np.uint8)
  got = compiled_cdist(x, y)
  expected = {"euclidean": [[20.0]], "sqeuclidean": [[400.0]], "cityblock": [[20.0]]}[metric]
  np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)
  assert got.dtype == np.float64


# ---------------------------------------------------------------------------
# #417: VJP pullback with computed dynamic output shapes (e.g. Conv1d l_out)
# ---------------------------------------------------------------------------


def _conv1d_primal(x, w):
  st, pad, dil = 1, 1, 1
  n, cin, l_in = x.shape
  cout, _wc, k = w.shape
  l_out = (l_in + 2 * pad - dil * (k - 1) - 1) // st + 1
  x_pad = np.zeros((n, cin, l_in + 2 * pad), dtype=x.dtype)
  x_pad[:, :, pad : pad + l_in] = x
  t_idx = np.arange(l_out)[None, :] * st + np.arange(k)[:, None] * dil
  cols = x_pad[:, :, t_idx]
  cols_2d = cols.transpose((0, 3, 1, 2)).reshape((n * l_out, cin * k))
  w_2d = w.reshape((cout, cin * k))
  return (cols_2d @ w_2d.T).reshape((n, l_out, cout)).transpose((0, 2, 1))


def test_issue_417_conv1d_vjp_pullback_and_shape_check():
  x = np.ones((2, 4, 10), dtype=np.float32)
  w = np.ones((6, 4, 3), dtype=np.float32)
  y, pb = par.vjp(_conv1d_primal, x, w)
  assert y.shape == (2, 6, 10)
  gx, gw = pb(np.ones_like(y))
  assert gx.shape == x.shape
  assert gw.shape == w.shape
  # Wrong cotangent shape must still raise ValueError at runtime.
  with pytest.raises(ValueError, match="cotangent shape"):
    pb(np.ones((2, 6, 9), dtype=np.float32))


# ---------------------------------------------------------------------------
# #420: CPU BLAS FlashAttention lowering preserves monoidal_tile metadata
# ---------------------------------------------------------------------------


def test_issue_420_cpu_blas_flash_monoid_preserves_monoidal_tile():
  from parakeet.syntax import ir

  @par.jit(backend="multicore")
  def attn(q, k, v, mask):
    scale = np.float32(q.shape[-1] ** -0.5)
    scores = (q @ k.transpose((0, 1, 3, 2))) * scale
    masked = np.where(mask, scores, np.float32(-1e9))
    shifted = np.exp(masked - np.max(masked, axis=-1, keepdims=True))
    probs = shifted / np.sum(shifted, axis=-1, keepdims=True)
    return probs @ v

  rng = np.random.default_rng(0)
  q = rng.normal(0.0, 0.2, (2, 4, 64, 32)).astype(np.float32)
  k = rng.normal(0.0, 0.2, (2, 4, 64, 32)).astype(np.float32)
  v = rng.normal(0.0, 0.2, (2, 4, 64, 32)).astype(np.float32)
  mask = np.tril(np.ones((64, 64), dtype=bool))
  spec = attn.specialize(q, k, v, mask)

  kinds = [
    st.monoidal_tile.kind
    for st in ir.walk_stmts(spec.function.body)
    if isinstance(st, ir.ParLoop) and st.monoidal_tile is not None
  ]
  for sf in spec.function.subfunctions:
    kinds.extend(
      st.monoidal_tile.kind
      for st in ir.walk_stmts(sf.body)
      if isinstance(st, ir.ParLoop) and st.monoidal_tile is not None
    )
  assert "flash_monoid" in kinds, f"expected flash_monoid plan on CPU ParLoop, got {kinds}"


def test_star_unpack_compile_time_list_in_jit():
  """Star-unpacking a compile-time Python list (including heterogeneous/string ListVal) works in @par.jit."""
  from parakeet.arrow import Table

  def pick(a, b, c):
    return a + 2 * b + 3 * c

  @par.jit
  def fn(x, tbl):
    vals = [x[0], x[1], x[2]]
    out = (*vals, x[3])
    cols = ["a", "b"]
    sub = tbl.select(*cols)
    return pick(*vals) + out[3] + np.sum(sub["a"] + sub["b"])

  x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
  tbl = Table({"a": np.array([10.0, 20.0]), "b": np.array([1.0, 2.0]), "c": np.array([99.0, 99.0])})
  assert fn(x, tbl) == pytest.approx(1.0 + 4.0 + 9.0 + 4.0 + 33.0)
