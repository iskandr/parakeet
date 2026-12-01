import numpy as np
import pytest

import parakeet as par
from parakeet.sparse import from_scipy, normalize_rows

sp = pytest.importorskip("scipy.sparse")


@par.jit
def product(a, x):
  return a @ x


@pytest.mark.parametrize("layout", ["csr", "csc"])
def test_duplicates_empty_rows_and_dense_rhs(layout):
  a = sp.csr_array(
    (np.array([2.0, 3.0, -1.0, 5.0]), np.array([1, 1, 3, 2]), np.array([0, 3, 3, 4])), shape=(3, 4)
  ).asformat(layout)
  wrapped = from_scipy(a)
  for k in ("data", "indices", "indptr"):
    assert np.shares_memory(getattr(wrapped, k), getattr(a, k))
  for x in (np.arange(4.0), np.arange(8.0).reshape(4, 2), np.empty((4, 0))):
    np.testing.assert_allclose(product(a, x), a @ x)


def test_normalize_and_annotated():
  ad = pytest.importorskip("anndata")
  data = ad.AnnData(sp.csr_matrix([[1.0, 2.0], [0.0, 0.0]]))
  data.obs["group"] = [4, 8]

  @par.jit
  def process(a):
    return normalize_rows(a.X).data, a.obs["group"].values

  values, groups = process(data)
  np.testing.assert_allclose(values, [1 / 3, 2 / 3])
  np.testing.assert_array_equal(groups, [4, 8])
