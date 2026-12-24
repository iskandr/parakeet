"""Borrowed compressed sparse matrices and the expression matrix of an AnnData object."""

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import UnsupportedError
from .lib.adverbs import imap, parfor, scatter_add
from .lib.ragged_lib import segment_ids


@dataclass(eq=False)
class CompressedMatrix:
  """Zero-copy CSR/CSC sparse matrix view (``data``, ``indices``, ``indptr``, ``shape``, ``format``) supporting ``@`` and AD."""

  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("data",)
  data: Any
  indices: Any
  indptr: Any
  shape: tuple
  format: str

  @property
  def T(self):
    return CompressedMatrix(
      self.data, self.indices, self.indptr, self.shape[::-1], "csc" if self.format == "csr" else "csr"
    )

  def dot(self, rhs):
    return self @ rhs

  def __matmul__(self, rhs):
    if rhs.ndim not in (1, 2) or self.shape[1] != rhs.shape[0]:
      raise ValueError("incompatible sparse matrix product dimensions")
    if self.data.dtype.kind == "b" or rhs.dtype.kind == "b":
      raise TypeError("boolean sparse products require a logical semiring")
    dtype = np.result_type(self.data, rhs)
    vals = self.data.astype(dtype)
    n, m = self.shape
    if self.format == "csc":
      cols = segment_ids(self.indptr, len(vals))
      if rhs.ndim == 1:
        return scatter_add(n, self.indices, vals * rhs[cols])

      def column(j):
        return scatter_add(n, self.indices, vals * rhs[cols, j])

      if rhs.shape[1] == 0:
        return np.empty((n, 0), dtype=dtype)
      return imap(column, (rhs.shape[1],)).T
    if rhs.ndim == 1:

      def row(i):
        total = dtype.type(0)
        for k in range(self.indptr[i], self.indptr[i + 1]):
          total += vals[k] * rhs[self.indices[k]]
        return total

      return imap(row, (n,))

    def element(ij):
      i, j = ij
      total = dtype.type(0)
      for k in range(self.indptr[i], self.indptr[i + 1]):
        total += vals[k] * rhs[self.indices[k], j]
      return total

    return imap(element, (n, rhs.shape[1]))


def from_scipy(matrix):
  """Share SciPy's current data, index and pointer arrays, including unsorted duplicates."""
  layout = matrix.format
  if layout not in ("csr", "csc") or matrix.ndim != 2:
    raise UnsupportedError("sparse inputs require a two-dimensional CSR or CSC matrix")
  m, n = matrix.shape
  outer, inner = (m, n) if layout == "csr" else (n, m)
  values, cols, ptr = matrix.data, matrix.indices, matrix.indptr
  if ptr.dtype.kind != "i" or cols.dtype.kind != "i" or values.dtype.kind not in "biuf":
    raise UnsupportedError("sparse inputs require signed index buffers and real numeric data")
  if ptr.ndim != 1 or len(ptr) != outer + 1 or ptr[0] != 0 or np.any(ptr[1:] < ptr[:-1]):
    raise ValueError("invalid compressed matrix pointers")
  used = int(ptr[-1])
  if values.ndim != 1 or cols.ndim != 1 or used > len(cols) or used > len(values):
    raise ValueError("compressed matrix pointers exceed buffer length")
  cols, values = cols[:used], values[:used]
  if used and (cols.min() < 0 or cols.max() >= inner):
    raise ValueError("sparse column or row index is out of bounds")
  return CompressedMatrix(values, cols, ptr, (int(m), int(n)), layout)


@dataclass(eq=False)
class AnnotatedMatrix:
  """In-memory single-cell expression matrix (dense or :class:`CompressedMatrix`) paired with observation and variable metadata tables."""

  __parakeet_record__ = True
  __parakeet_ad_fields__ = ("X",)
  X: Any
  obs: Any
  var: Any
  obs_names: Any
  var_names: Any


def from_anndata(obj):
  """Adapt an in-memory ``AnnData`` object into an :class:`AnnotatedMatrix` for ``@par.jit``."""
  from .pandas import from_pandas
  from .ragged import RaggedArray

  if obj.isbacked or obj.X is None:
    raise UnsupportedError("AnnData requires an in-memory expression matrix")
  x = obj.X
  if not isinstance(x, np.ndarray):
    if not hasattr(x, "format"):
      raise UnsupportedError("AnnData.X requires a dense array, CSR or CSC")
    x = from_scipy(x)

  def names(index):
    return RaggedArray.from_sequences(
      [np.frombuffer(name.encode("utf8"), dtype="u1") for name in index], dtype=np.uint8
    )

  return AnnotatedMatrix(x, from_pandas(obj.obs), from_pandas(obj.var), names(obj.obs_names), names(obj.var_names))


def normalize_rows(matrix, target=1.0):
  """Scale CSR row sums to a common target. A zero-total row keeps its data."""
  if matrix.format != "csr" or matrix.data.dtype.kind != "f":
    raise ValueError("normalize_rows needs floating CSR data")
  data = matrix.data
  indptr = matrix.indptr
  n = matrix.shape[0]
  nnz = len(data)
  if len(indptr) < n + 1 or indptr[0] != 0 or indptr[n] > nnz:
    raise ValueError("invalid CSR matrix pointers")
  out = np.empty(nnz, dtype=data.dtype)
  tgt = data.dtype.type(target)
  zero = data.dtype.type(0)

  def _row(i):
    lo = np.int64(indptr[i])
    hi = np.int64(indptr[i + 1])
    if lo < 0 or hi > nnz:
      raise IndexError("CSR indptr out of range")
    row_data = data[lo:hi]
    s = np.sum(row_data)
    if s == zero:
      out[lo:hi] = row_data
    else:
      out[lo:hi] = row_data * (tgt / s)

  parfor(_row, n)
  tail_start = indptr[n]
  if tail_start < nnz:

    def _tail(k):
      out[tail_start + k] = data[tail_start + k]

    parfor(_tail, nnz - tail_start)
  return CompressedMatrix(out, matrix.indices, indptr, matrix.shape, matrix.format)
