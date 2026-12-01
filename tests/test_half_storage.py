import numpy as np
import pytest

import parakeet as par


@par.jit
def widen(x):
  return x.astype(np.float32)


@par.jit
def narrow(x):
  return x.astype(np.float16)


def test_half_casts_cover_subnormals_and_double_rounding():
  raw = np.arange(65536, dtype=np.uint16).view(np.float16)
  with np.errstate(invalid="ignore"):
    np.testing.assert_equal(widen(raw), raw.astype(np.float32))
  halfway = np.array([1 + 2**-11, 2**-25])
  x = np.concatenate((halfway, np.nextafter(halfway, np.inf), -halfway, [-0.0, np.nan, np.inf]))
  got = narrow(x)
  np.testing.assert_equal(got, x.astype(np.float16))
  np.testing.assert_array_equal(np.signbit(got), np.signbit(x))


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_grouped_products_accumulate_in_float32(dtype):
  typ = np.float16 if dtype == "float16" else pytest.importorskip("ml_dtypes").bfloat16
  rng = np.random.default_rng(786)
  a = (rng.integers(-32, 33, (11, 64)) / 32).astype(typ)
  b = (rng.integers(-32, 33, (3, 64, 13)) / 32).astype(typ)
  offsets = np.array([0, 4, 4, 11])
  out = par.grouped_matmul(par.RaggedArray(a, offsets), b).values
  expected = np.concatenate([a[i:j].astype("f") @ w.astype("f") for i, j, w in zip(offsets[:-1], offsets[1:], b)])
  assert out.dtype == a.dtype
  np.testing.assert_array_equal(out.astype("f"), expected.astype(typ).astype("f"))
