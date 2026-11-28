"""Thin, zero-sidecar pandas-style wrapper over :mod:`parakeet.arrow` and core ``Index*`` primitives.

Rather than maintaining a separate DataFrame engine or pandas-specific IR,
every type here is a thin compile-time record (``__parakeet_record__ = True``)
backed directly by :class:`parakeet.arrow.Table`,
:class:`parakeet.arrow.MaskedArray`, :class:`parakeet.RaggedArray`,
:class:`parakeet.SortedIndex`, and :class:`parakeet.FrozenHashTable`:

* Elementwise column arithmetic & comparisons -> ``IndexMap``
* Masked reductions (``sum``, ``mean``, ``min``, ``max``, ``count``) -> ``IndexReduce(where=valid)``
* Row filtering (``df[mask]``, ``dropna``) -> ``IndexFilter``
* ``groupby(keys).sum()/prod()/min()/max()/mean()/count()`` -> ``par.scatter_reduce`` (fused single-pass ``IndexScatter``)
* Keyed joins (``merge`` / ``map_join``) -> ``FrozenHashTable`` / ``SortedIndex``

Zero hard dependency on ``pandas``: ``from_pandas`` / ``to_pandas`` exchange
buffers zero-copy via the Apache Arrow C Data Interface on pandas 3+ (with a
clean NumPy column fallback on pandas 2.x).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import arrow as _arrow
from .arrow import MaskedArray, Table
from .index import FrozenHashTable
from .lib.adverbs import map as _pmap
from .lib.adverbs import scatter_reduce
from .ragged import RaggedArray

SUPPORTED_OPERATIONS: dict[str, str] = {
  "Series arithmetic & comparisons": "+, -, *, /, &, |, ~, <, <=, >, >=, ==, != (with null propagation on MaskedArray -> IndexMap)",
  "Series reductions": "sum(), mean(), min(), max(), count(), std(), var(), cumsum() -> IndexReduce / IndexScan",
  "Series null handling": "isna(), notna(), fillna(value), dropna() -> IndexMap / IndexFilter",
  "DataFrame column access & mutation": "df['col'], df.select(*cols), df.assign(**cols), len(df) -> compile-time Record",
  "DataFrame row filtering": "df[mask], df.filter(mask) (dense bool or MaskedArray mask) -> IndexFilter",
  "DataFrame GroupBy aggregations": "df.groupby(key_col, n_groups).sum() / .mean() / .min() / .max() / .prod() / .count() -> fused IndexScatter",
  "Keyed hash join": "df.join_lookup(key_col, index, default=0) -> FrozenHashTable O(1) lookup",
  "pandas / Arrow interop": "from_pandas(df_or_s), to_pandas(obj), __arrow_c_array__, __arrow_c_stream__",
}

UNSUPPORTED_OPERATIONS: dict[str, str] = {
  "Index / MultiIndex alignment": "Parakeet tables are positional (0..N-1); align keys explicitly before calling @par.jit",
  "Arbitrary Python object columns": "Only numeric, bool, MaskedArray, and RaggedArray[uint8] (ASCII/UTF-8 bytes) columns are supported",
  "Timezone-aware datetime / Period / Timedelta": "Convert timestamps to integer epoch units (int64) before @par.jit",
  "String regex & locale collation": "Use RaggedArray[uint8], par.Alphabet, and byte-level kernels instead",
  "Dynamic-cardinality string groupby": "Encode string/arbitrary group keys to dense integer group IDs 0..K-1 (e.g. via np.unique / categorical codes)",
  "pivot / pivot_table / melt / stack / unstack": "Reshape or construct dense/CSR arrays explicitly",
  "rolling / expanding custom Python UDFs": "Write window loops or par.scan / par.imap directly inside @par.jit",
  "DataFrame.apply(axis=1) with dynamic types": "Use par.map or columnwise expressions inside @par.jit",
}


@dataclass(frozen=True)
class Series:
  """Thin 1D column wrapper over a dense ``ndarray`` or :class:`~parakeet.arrow.MaskedArray`."""

  __parakeet_record__ = True
  __array_ufunc__ = None

  values: Any
  name: str = ""

  def __bool__(self):
    raise ValueError("The truth value of a Series is ambiguous. Use .any() or .all().")

  @classmethod
  def from_array(cls, data, valid=None, *, name: str = "") -> Series:
    if isinstance(data, Series):
      return Series(data.values, name=name or data.name)
    if valid is not None:
      return cls(MaskedArray.from_array(data, valid), name=name)
    if isinstance(data, (MaskedArray, RaggedArray)):
      return cls(data, name=name)
    return cls(np.asarray(data), name=name)

  def __len__(self):
    return len(self.values)

  def __getitem__(self, idx):
    if isinstance(idx, Series):
      return Series(self.values[idx.values], self.name)
    return Series(self.values[idx], self.name)

  def isna(self):
    if isinstance(self.values, MaskedArray):
      return Series(self.values.isna(), self.name)
    return Series(
      np.isnan(self.values) if self.values.dtype.kind == "f" else np.zeros(len(self.values), dtype=np.bool_), self.name
    )

  def notna(self):
    if isinstance(self.values, MaskedArray):
      return Series(self.values.notna(), self.name)
    return Series(
      np.logical_not(np.isnan(self.values))
      if self.values.dtype.kind == "f"
      else np.ones(len(self.values), dtype=np.bool_),
      self.name,
    )

  def fillna(self, value):
    if isinstance(self.values, MaskedArray):
      return Series(self.values.fillna(value), self.name)
    return Series(np.where(np.isnan(self.values), value, self.values), self.name)

  def dropna(self):
    if isinstance(self.values, MaskedArray):
      return Series(self.values.dropna(), self.name)
    return Series(self.values[np.logical_not(np.isnan(self.values))], self.name)

  def count(self):
    if isinstance(self.values, MaskedArray):
      return self.values.count()
    return len(self.values)

  def sum(self):
    if isinstance(self.values, MaskedArray):
      return self.values.sum()
    return np.sum(self.values)

  def mean(self):
    if isinstance(self.values, MaskedArray):
      return self.values.mean()
    return np.mean(self.values)

  def min(self):
    if isinstance(self.values, MaskedArray):
      return self.values.min()
    return np.min(self.values)

  def max(self):
    if isinstance(self.values, MaskedArray):
      return self.values.max()
    return np.max(self.values)

  def var(self, ddof=1):
    if isinstance(self.values, MaskedArray):
      v = self.values.dropna()
      return np.var(v, ddof=ddof)
    return np.var(self.values, ddof=ddof)

  def std(self, ddof=1):
    return np.sqrt(self.var(ddof=ddof))

  def cumsum(self):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.cumsum(self.values.fillna(0)), self.values.valid), self.name)
    return Series(np.cumsum(self.values), self.name)

  def __neg__(self):
    return Series(-self.values, self.name)

  def __pos__(self):
    return Series(+self.values, self.name)

  def __abs__(self):
    return Series(abs(self.values), self.name)

  def __invert__(self):
    return Series(~self.values, self.name)

  def __add__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values + rhs, self.name)

  def __radd__(self, other):
    return Series(other + self.values, self.name)

  def __sub__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values - rhs, self.name)

  def __rsub__(self, other):
    return Series(other - self.values, self.name)

  def __mul__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values * rhs, self.name)

  def __rmul__(self, other):
    return Series(other * self.values, self.name)

  def __truediv__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values / rhs, self.name)

  def __rtruediv__(self, other):
    return Series(other / self.values, self.name)

  def __and__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values & rhs, self.name)

  def __rand__(self, other):
    return Series(other & self.values, self.name)

  def __or__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values | rhs, self.name)

  def __ror__(self, other):
    return Series(other | self.values, self.name)

  def __lt__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values < rhs, self.name)

  def __le__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values <= rhs, self.name)

  def __gt__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values > rhs, self.name)

  def __ge__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values >= rhs, self.name)

  def __eq__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values == rhs, self.name)

  def __ne__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values != rhs, self.name)

  def __arrow_c_array__(self, requested_schema=None):
    return _arrow.to_arrow(self.values, requested_schema=requested_schema)


@dataclass(frozen=True)
class GroupBy:
  """Grouped view of a :class:`DataFrame` lowering aggregations directly to ``IndexScatter``."""

  __parakeet_record__ = True

  frame: DataFrame
  keys: Any
  n_groups: Any
  key_valid: Any = None

  def _agg_col(self, col, op: str):
    if isinstance(col, MaskedArray):
      mask = col.valid if self.key_valid is None else (col.valid & self.key_valid)
      return scatter_reduce(self.n_groups, self.keys, col.data, op=op, where=mask)
    return scatter_reduce(self.n_groups, self.keys, col, op=op, where=self.key_valid)

  def _count_col(self, col):
    ones = np.ones(len(self.keys), dtype=np.int64)
    if isinstance(col, MaskedArray):
      mask = col.valid if self.key_valid is None else (col.valid & self.key_valid)
      return scatter_reduce(self.n_groups, self.keys, ones, op="add", where=mask)
    return scatter_reduce(self.n_groups, self.keys, ones, op="add", where=self.key_valid)

  def sum(self, col_name: str):
    return self._agg_col(self.frame.table.columns[col_name], "add")

  def prod(self, col_name: str):
    return self._agg_col(self.frame.table.columns[col_name], "mul")

  def min(self, col_name: str):
    return self._agg_col(self.frame.table.columns[col_name], "min")

  def max(self, col_name: str):
    return self._agg_col(self.frame.table.columns[col_name], "max")

  def count(self, col_name: str):
    return self._count_col(self.frame.table.columns[col_name])

  def mean(self, col_name: str):
    col = self.frame.table.columns[col_name]
    s = self._agg_col(col, "add")
    c = self._count_col(col)
    return s.astype(np.float64) / c.astype(np.float64)


@dataclass(frozen=True)
class DataFrame:
  """Thin columnar DataFrame record wrapping :class:`~parakeet.arrow.Table`."""

  __parakeet_record__ = True

  table: Table

  @classmethod
  def from_dict(cls, columns: dict[str, Any]) -> DataFrame:
    norm = {
      k: (v.values if isinstance(v, Series) else (v if isinstance(v, (MaskedArray, RaggedArray)) else np.asarray(v)))
      for k, v in columns.items()
    }
    return cls(Table(norm))

  @property
  def columns(self) -> tuple[str, ...]:
    return self.table.column_names

  def __len__(self):
    return len(self.table)

  def __getitem__(self, key):
    if isinstance(key, str):
      return Series(self.table.columns[key], key)
    if isinstance(key, Series):
      return DataFrame(self.table.filter(key.values))
    return DataFrame(self.table.filter(key))

  def filter(self, mask):
    m = mask.values if isinstance(mask, Series) else mask
    return DataFrame(self.table.filter(m))

  def select(self, *names: str):
    return DataFrame(self.table.select(*names))

  def assign(self, **cols):
    cur = self.table
    for k, v in cols.items():
      cur = cur.with_column(k, v.values if isinstance(v, Series) else v)
    return DataFrame(cur)

  def groupby(self, key_col: str, n_groups):
    raw = self.table.columns[key_col]
    if isinstance(raw, MaskedArray):
      return GroupBy(self, raw.data, n_groups, raw.valid)
    return GroupBy(self, raw, n_groups, None)

  def join_lookup(self, key_col: str, index: FrozenHashTable, default=0):
    """O(1) compiled hash join lookup of ``self[key_col]`` against a :class:`FrozenHashTable`.

    When ``self[key_col]`` is a :class:`~parakeet.arrow.MaskedArray`, null keys
    produce null outputs (with ``default`` in the underlying data buffer) rather
    than looking up the masked payload value.
    """
    keys = self.table.columns[key_col]
    if isinstance(keys, MaskedArray):
      raw = _pmap(lambda k: index.get(k, default), keys.data)
      return MaskedArray(np.where(keys.valid, raw, default), keys.valid)
    return _pmap(lambda k: index.get(k, default), keys)

  def __arrow_c_array__(self, requested_schema=None):
    return self.table.__arrow_c_array__(requested_schema=requested_schema)

  def __arrow_c_stream__(self, requested_schema=None):
    return self.table.__arrow_c_stream__(requested_schema=requested_schema)


def from_pandas(obj: Any) -> Series | DataFrame:
  """Import a pandas ``Series`` or ``DataFrame`` (zero-copy via Arrow on pandas 3+,
  with NumPy column fallback on pandas 2.x)."""
  if isinstance(obj, (Series, DataFrame)):
    return obj
  if isinstance(obj, Table):
    return DataFrame(obj)
  if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
    imported = _arrow.from_arrow(obj)
    if isinstance(imported, Table):
      return DataFrame(imported)
    return Series(imported, name=str(getattr(obj, "name", "") or ""))
  # Fallback for pandas 2.x DataFrames/Series without PyCapsule Arrow protocol
  if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
    cols = {str(c): np.asarray(obj[c]) for c in obj.columns}
    return DataFrame(Table(cols))
  if hasattr(obj, "__array__"):
    return Series(np.asarray(obj), name=str(getattr(obj, "name", "") or ""))
  raise TypeError(f"cannot import {type(obj).__module__}.{type(obj).__name__} via from_pandas()")


def _col_to_pandas_values(v: Any):
  if isinstance(v, MaskedArray):
    valid = np.asarray(v.valid, dtype=bool)
    if isinstance(v.data, RaggedArray):
      is_utf8 = v.data.values.dtype == np.uint8
      return [
        None if not ok else (bytes(v.data[i]).decode("utf-8", errors="replace") if is_utf8 else v.data[i])
        for i, ok in enumerate(valid)
      ]
    data = np.asarray(v.data)
    if data.dtype.kind == "f":
      arr = data.astype(np.float64, copy=True)
      arr[~valid] = np.nan
      return arr
    arr = data.astype(object, copy=True)
    arr[~valid] = None
    return arr
  if isinstance(v, RaggedArray):
    is_utf8 = v.values.dtype == np.uint8
    return [bytes(v[i]).decode("utf-8", errors="replace") if is_utf8 else v[i] for i in range(len(v))]
  return np.asarray(v)


def to_pandas(obj: Series | DataFrame | Table | MaskedArray):
  """Convert a Parakeet :class:`DataFrame`, :class:`Series`, :class:`Table`, or
  :class:`MaskedArray` to a pandas object (requires ``pandas`` installed)."""
  import pandas as _pd

  if isinstance(obj, DataFrame):
    obj = obj.table
  if isinstance(obj, Table):
    if hasattr(_pd.DataFrame, "from_arrow"):
      try:
        return _pd.DataFrame.from_arrow(obj)
      except Exception:  # noqa: BLE001
        pass
    out = {k: _col_to_pandas_values(v) for k, v in obj.columns.items()}
    return _pd.DataFrame(out)
  if isinstance(obj, Series):
    return _pd.Series(_col_to_pandas_values(obj.values), name=obj.name or None)
  if isinstance(obj, MaskedArray):
    return to_pandas(Series(obj))
  raise TypeError(f"to_pandas() does not accept {type(obj).__name__}")


def supported() -> dict[str, str]:
  """Return supported tabular / pandas-style operations and their underlying primitives."""
  return dict(SUPPORTED_OPERATIONS)


def unsupported() -> dict[str, str]:
  """Return pandas features not supported in Parakeet, with explanations."""
  return dict(UNSUPPORTED_OPERATIONS)


__all__ = [
  "SUPPORTED_OPERATIONS",
  "UNSUPPORTED_OPERATIONS",
  "DataFrame",
  "GroupBy",
  "Series",
  "from_pandas",
  "supported",
  "to_pandas",
  "unsupported",
]
