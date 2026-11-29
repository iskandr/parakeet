"""Thin, zero-sidecar pandas-style wrapper over :mod:`parakeet.arrow` and core ``Index*`` primitives.

Rather than maintaining a separate DataFrame engine or pandas-specific IR,
every type here is a thin compile-time record (``__parakeet_record__ = True``)
backed directly by :class:`parakeet.arrow.Table`,
:class:`parakeet.arrow.MaskedArray`, :class:`parakeet.RaggedArray`,
:class:`parakeet.SortedIndex`, and :class:`parakeet.FrozenHashTable`:

* Elementwise column arithmetic, shifts, windows & comparisons -> ``IndexMap``
* Masked reductions (``sum``, ``mean``, ``min``, ``max``, ``var``, ``std``, ``count``) -> ``IndexReduce(where=valid)``
* Row filtering (``df[mask]``, ``dropna``) -> ``IndexFilter`` (+ ``IndexExpand`` for ``RaggedArray`` columns)
* ``groupby(keys)`` aggregations & transforms -> ``par.scatter_reduce`` (fused single-pass ``IndexScatter``)
* Exponential moving averages (``ewm(alpha=...).mean()``) -> chunkwise parallel affine ``IndexScan``
* Keyed joins (``merge`` / ``join_lookup``) -> ``np.argsort`` + ``np.searchsorted`` / ``FrozenHashTable``

API versioning policy
---------------------
* **Canonical contract:** pandas 3.0 Copy-on-Write / Arrow-first semantics
  (immutable transforms, ``ddof=1`` default on ``var``/``std``, Arrow-native
  null propagation via :class:`~parakeet.arrow.MaskedArray`; ``inplace=True``
  is rejected loudly).
* **Boundary compatibility (pandas 2.x and 3+):** zero hard dependency on
  ``pandas``. :func:`from_pandas` / :func:`to_pandas` use the Arrow PyCapsule
  protocol (``__arrow_c_stream__`` / ``__arrow_c_array__``) when available
  (pandas 3+ and Arrow-backed pandas 2.x columns), and fall back cleanly to
  pandas 2.x nullable ``ExtensionArray`` (``_data``/``_mask``), ``object``
  string arrays (packed to ``RaggedArray[uint8]``), and dense NumPy columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from . import arrow as _arrow
from .arrow import MaskedArray, Table
from .index import FrozenHashTable
from .lib.adverbs import imap as _pimap
from .lib.adverbs import map as _pmap
from .lib.adverbs import scan as _pscan
from .lib.adverbs import scatter_reduce
from .ragged import RaggedArray

API_BASELINE: dict[str, str] = {
  "library": "pandas",
  "target_api": "pandas 2.2+ / 3.x (pandas 3.0 Copy-on-Write & Arrow-first canonical semantics)",
  "semantics": "Immutable Copy-on-Write transforms (no inplace=True), ddof=1 default for var/std, Arrow-native MaskedArray nulls",
  "version_strategy": "Protocol-first Arrow PyCapsule boundary on pandas 3+ with capability-detected ExtensionArray/NumPy adapter on pandas 2.x",
}

SUPPORTED_OPERATIONS: dict[str, str] = {
  "Series arithmetic & comparisons": "+, -, *, /, &, |, ~, <, <=, >, >=, ==, !=, abs(), clip(), round(), astype() -> IndexMap",
  "Series reductions & order stats": "sum(), mean(), min(), max(), count(), std(ddof=1), var(ddof=1), any(), all(), idxmin(), idxmax(), median(), quantile(q)",
  "Series null handling": "isna(), notna(), fillna(value), dropna() -> IndexMap / IndexFilter",
  "Series transforms & windows": "shift(), diff(), pct_change(), isin(), cumsum(), cumprod(), cummax(), cummin(), rolling(w).{sum,mean,min,max,var,std}(), ewm(alpha=...).mean()",
  "Series sorting & uniqueness": "sort_values(), argsort(), nlargest(), nsmallest(), unique(), nunique(), value_counts()",
  "DataFrame column & row ops": "df['col'], df[['a', 'b']], df[mask], df.iloc[...], head(), tail(), select(), assign(), drop(), rename(), dropna(), fillna(), sort_values(), nlargest(), nsmallest(), len(df), 'col' in df, iter(df)",
  "DataFrame GroupBy aggregations": "df.groupby(key_col, n_groups=None).sum()/mean()/min()/max()/prod()/count()/var()/std()/agg()/transform() -> fused IndexScatter",
  "Joins & concatenation": "df.merge(right, on=..., how='left'|'inner'), df.join_lookup(key_col, index, default=0), parakeet.pandas.concat(objs)",
  "pandas / Arrow interop": "Direct pd.DataFrame/pd.Series args in @par.jit, from_pandas(), to_pandas(), __arrow_c_array__, __arrow_c_stream__",
}

UNSUPPORTED_OPERATIONS: dict[str, str] = {
  "Index / MultiIndex alignment": "Parakeet tables are positional (0..N-1); align keys explicitly before calling @par.jit",
  "inplace=True mutations": "Follows pandas 3.0 Copy-on-Write semantics; assign the returned DataFrame/Series instead",
  "Arbitrary Python object columns": "Only numeric, bool, MaskedArray, and RaggedArray[uint8] (UTF-8 bytes) columns are supported",
  "Timezone-aware datetime / Period / Timedelta": "Convert timestamps to integer epoch units (int64) before @par.jit",
  "String regex & locale collation": "Use RaggedArray[uint8], par.Alphabet, and byte-level kernels instead",
  "Dynamic-cardinality string groupby": "Encode string group keys to integer IDs first (arbitrary integer keys work directly with n_groups=None)",
  "pivot / pivot_table / melt / stack / unstack": "Reshape or construct dense/CSR arrays explicitly",
  "rolling / expanding custom Python UDFs": "Use rolling(w).{sum,mean,min,max,var,std}(), ewm(alpha=...).mean(), or par.imap / par.scan directly",
  "DataFrame.apply(axis=1) with dynamic types": "Use par.map or columnwise expressions inside @par.jit",
}


def _zero_for(arr):
  return 0.0 if arr.dtype.kind == "f" else 0


def _min_sentinel(arr):
  dt = arr.dtype
  if dt.kind == "f":
    return -np.inf
  if dt.kind == "u":
    return 0
  if dt == np.int8:
    return np.int8(-128)
  if dt == np.int16:
    return np.int16(-32768)
  if dt == np.int32:
    return np.int32(-2147483648)
  return np.int64(-(1 << 63))


def _max_sentinel(arr):
  dt = arr.dtype
  if dt.kind == "f":
    return np.inf
  if dt == np.uint8:
    return np.uint8(255)
  if dt == np.uint16:
    return np.uint16(65535)
  if dt == np.uint32:
    return np.uint32(4294967295)
  if dt == np.uint64:
    return np.uint64((1 << 64) - 1)
  if dt == np.int8:
    return np.int8(127)
  if dt == np.int16:
    return np.int16(32767)
  if dt == np.int32:
    return np.int32(2147483647)
  return np.int64((1 << 63) - 1)


@dataclass(frozen=True)
class Rolling:
  """Fixed-window rolling view over a :class:`Series` lowering to parallel ``IndexMap``."""

  __parakeet_record__ = True

  series: Series
  window: Any

  def _apply(self, agg_kind: str, ddof: int = 1):
    w = self.window
    vals = self.series.values
    n = len(vals)
    is_masked = isinstance(vals, MaskedArray)
    data = vals.data if is_masked else vals

    def _window_stat(i):
      if i + 1 < w:
        return np.nan
      sl = data[i + 1 - w : i + 1]
      if agg_kind == "sum":
        return float(np.sum(sl))
      if agg_kind == "mean":
        return float(np.mean(sl))
      if agg_kind == "min":
        return float(np.min(sl))
      if agg_kind == "max":
        return float(np.max(sl))
      if agg_kind == "var":
        return float(np.var(sl, ddof=ddof))
      return float(np.std(sl, ddof=ddof))

    out_d = _pimap(_window_stat, n)
    if is_masked:
      valid = vals.valid
      out_v = _pimap(lambda i: False if i + 1 < w else bool(np.all(valid[i + 1 - w : i + 1])), n)
      return Series(MaskedArray(out_d, out_v), self.series.name)
    return Series(out_d, self.series.name)

  def sum(self):
    return self._apply("sum")

  def mean(self):
    return self._apply("mean")

  def min(self):
    return self._apply("min")

  def max(self):
    return self._apply("max")

  def var(self, ddof=1):
    return self._apply("var", ddof=ddof)

  def std(self, ddof=1):
    return self._apply("std", ddof=ddof)


@dataclass(frozen=True)
class EWM:
  """Exponentially weighted moving view over a :class:`Series` (``adjust=False``).

  Emits a canonical first-order affine recurrence ``s = (1 - alpha) * s + alpha * x[t]``
  that triggers Parakeet's chunkwise parallel affine prefix scan across CPU cores.
  """

  __parakeet_record__ = True

  series: Series
  alpha: Any

  def mean(self):
    vals = self.series.values
    if isinstance(vals, MaskedArray):
      x = vals.data
      valid = vals.valid
      n = len(x)
      out = np.empty(n, dtype=np.result_type(x, np.float32))
      a = self.alpha
      decay = 1.0 - a
      s = np.nan
      has_init = False
      for t in range(n):
        if valid[t]:
          if has_init:
            s = decay * s + a * x[t]
          else:
            s = x[t] * 1.0
            has_init = True
        out[t] = s
      return Series(MaskedArray(out, valid), self.series.name)
    x = vals
    n = len(x)
    out = np.empty(n, dtype=np.result_type(x, np.float32))
    if n == 0:
      return Series(out, self.series.name)
    a = self.alpha
    decay = 1.0 - a
    s = x[0] * 1.0
    out[0] = s
    for t in range(1, n):
      s = decay * s + a * x[t]
      out[t] = s
    return Series(out, self.series.name)


@dataclass(frozen=True)
class Series:
  """Thin 1D column wrapper over a dense ``ndarray``, :class:`~parakeet.arrow.MaskedArray`,
  or :class:`~parakeet.RaggedArray`."""

  __parakeet_record__ = True
  __array_ufunc__ = None

  values: Any
  name: str = ""

  @classmethod
  def from_array(cls, data, valid=None, *, name: str = "") -> Series:
    if isinstance(data, Series):
      return Series(data.values, name=name or data.name)
    if valid is not None:
      return cls(MaskedArray.from_array(data, valid), name=name)
    if isinstance(data, (MaskedArray, RaggedArray)):
      return cls(data, name=name)
    return cls(np.asarray(data), name=name)

  def __bool__(self):
    raise ValueError("The truth value of a Series is ambiguous. Use .any() or .all().")

  def __len__(self):
    return len(self.values)

  def __iter__(self):
    if isinstance(self.values, MaskedArray):
      return iter(self.values.data)
    return iter(self.values)

  def __getitem__(self, idx):
    if isinstance(idx, Series):
      return Series(self.values[idx.values], self.name)
    if isinstance(idx, (int, np.integer)):
      if isinstance(self.values, MaskedArray):
        return self.values.data[idx]
      return self.values[idx]
    return Series(self.values[idx], self.name)

  def head(self, n=5):
    return self[:n]

  def tail(self, n=5):
    start = len(self.values) - n
    return self[start if start > 0 else 0 :]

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
    if self.values.dtype.kind == "f":
      return Series(np.where(np.isnan(self.values), value, self.values), self.name)
    return self

  def dropna(self):
    if isinstance(self.values, MaskedArray):
      return Series(self.values.dropna(), self.name)
    if self.values.dtype.kind == "f":
      return Series(self.values[np.logical_not(np.isnan(self.values))], self.name)
    return self

  def clip(self, lower=None, upper=None):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.clip(self.values.data, lower, upper), self.values.valid), self.name)
    return Series(np.clip(self.values, lower, upper), self.name)

  def abs(self):
    return abs(self)

  def round(self, decimals=0):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.round(self.values.data, decimals), self.values.valid), self.name)
    return Series(np.round(self.values, decimals), self.name)

  def astype(self, dtype):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(self.values.data.astype(dtype), self.values.valid), self.name)
    return Series(self.values.astype(dtype), self.name)

  def count(self):
    if isinstance(self.values, MaskedArray):
      return self.values.count()
    if self.values.dtype.kind == "f":
      return np.sum(np.logical_not(np.isnan(self.values)).astype(np.int64))
    return len(self.values)

  def sum(self):
    if isinstance(self.values, MaskedArray):
      return self.values.sum()
    if self.values.dtype.kind == "f":
      return np.sum(self.values[np.logical_not(np.isnan(self.values))])
    return np.sum(self.values)

  def mean(self):
    if isinstance(self.values, MaskedArray):
      return self.values.mean()
    if self.values.dtype.kind == "f":
      return np.mean(self.values[np.logical_not(np.isnan(self.values))])
    return np.mean(self.values)

  def min(self):
    if isinstance(self.values, MaskedArray):
      return self.values.min()
    if self.values.dtype.kind == "f":
      return np.min(self.values[np.logical_not(np.isnan(self.values))])
    return np.min(self.values)

  def max(self):
    if isinstance(self.values, MaskedArray):
      return self.values.max()
    if self.values.dtype.kind == "f":
      return np.max(self.values[np.logical_not(np.isnan(self.values))])
    return np.max(self.values)

  def any(self):
    if isinstance(self.values, MaskedArray):
      return np.any(self.values.data[self.values.valid])
    return np.any(self.values)

  def all(self):
    if isinstance(self.values, MaskedArray):
      return np.all(self.values.data[self.values.valid])
    return np.all(self.values)

  def idxmin(self):
    if isinstance(self.values, MaskedArray):
      clean = np.where(self.values.valid, self.values.data.astype(np.float64), np.inf)
      return np.argmin(clean)
    if self.values.dtype.kind == "f":
      return np.argmin(np.where(np.isnan(self.values), np.inf, self.values))
    return np.argmin(self.values)

  def idxmax(self):
    if isinstance(self.values, MaskedArray):
      clean = np.where(self.values.valid, self.values.data.astype(np.float64), -np.inf)
      return np.argmax(clean)
    if self.values.dtype.kind == "f":
      return np.argmax(np.where(np.isnan(self.values), -np.inf, self.values))
    return np.argmax(self.values)

  def var(self, ddof=1):
    if isinstance(self.values, MaskedArray):
      v = self.values.dropna()
      return np.var(v, ddof=ddof)
    if self.values.dtype.kind == "f":
      return np.var(self.values[np.logical_not(np.isnan(self.values))], ddof=ddof)
    return np.var(self.values, ddof=ddof)

  def std(self, ddof=1):
    return np.sqrt(self.var(ddof=ddof))

  def quantile(self, q=0.5):
    if isinstance(self.values, MaskedArray):
      clean = self.values.dropna()
    elif self.values.dtype.kind == "f":
      clean = self.values[np.logical_not(np.isnan(self.values))]
    else:
      clean = self.values
    s = np.sort(clean)
    n = len(s)
    if n == 0:
      return np.nan
    pos = q * (n - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac

  def median(self):
    return self.quantile(0.5)

  def argsort(self, ascending=True):
    if isinstance(self.values, MaskedArray):
      # Place nulls last regardless of ascending/descending
      sentinel = np.inf if ascending else -np.inf
      key = np.where(self.values.valid, self.values.data.astype(np.float64), sentinel)
      if ascending:
        return np.argsort(key)
      return np.argsort(-key)
    if not ascending and self.values.dtype.kind == "f":
      return np.argsort(-self.values)
    order = np.argsort(self.values)
    return order if ascending else order[::-1]

  def sort_values(self, ascending=True):
    order = self.argsort(ascending=ascending)
    return Series(self.values[order], self.name)

  def nlargest(self, n=5):
    return self.sort_values(ascending=False).head(n)

  def nsmallest(self, n=5):
    return self.sort_values(ascending=True).head(n)

  def unique(self):
    clean = self.values.dropna() if isinstance(self.values, MaskedArray) else self.values
    return np.unique(clean)

  def nunique(self):
    return len(self.unique())

  def value_counts(self):
    clean = self.values.dropna() if isinstance(self.values, MaskedArray) else self.values
    vals, cnts = np.unique(clean, return_counts=True)
    order = np.argsort(-cnts)
    return DataFrame(Table({"value": vals[order], "count": cnts[order]}))

  def cumsum(self):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.cumsum(self.values.fillna(0)), self.values.valid), self.name)
    return Series(np.cumsum(self.values), self.name)

  def cumprod(self):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.cumprod(self.values.fillna(1)), self.values.valid), self.name)
    return Series(np.cumprod(self.values), self.name)

  def cummax(self):
    if isinstance(self.values, MaskedArray):
      fill = _min_sentinel(self.values.data)
      return Series(
        MaskedArray(_pscan(np.maximum, self.values.fillna(fill)), self.values.valid),
        self.name,
      )
    return Series(_pscan(np.maximum, self.values), self.name)

  def cummin(self):
    if isinstance(self.values, MaskedArray):
      fill = _max_sentinel(self.values.data)
      return Series(
        MaskedArray(_pscan(np.minimum, self.values.fillna(fill)), self.values.valid),
        self.name,
      )
    return Series(_pscan(np.minimum, self.values), self.name)

  def shift(self, periods=1, fill_value=None):
    n = len(self.values)
    k = periods
    if isinstance(self.values, MaskedArray):
      d = self.values.data
      v = self.values.valid
      fill = fill_value if fill_value is not None else _zero_for(d)
      out_d = _pimap(lambda i: d[i - k] if (0 <= i - k < n) else fill, n)
      if fill_value is not None:
        out_v = _pimap(lambda i: v[i - k] if (0 <= i - k < n) else True, n)
      else:
        out_v = _pimap(lambda i: v[i - k] if (0 <= i - k < n) else False, n)
      return Series(MaskedArray(out_d, out_v), self.name)
    d = self.values
    if fill_value is not None:
      return Series(_pimap(lambda i: d[i - k] if (0 <= i - k < n) else fill_value, n), self.name)
    if d.dtype.kind == "f":
      return Series(_pimap(lambda i: d[i - k] if (0 <= i - k < n) else np.nan, n), self.name)
    fill = _zero_for(d)
    out_d = _pimap(lambda i: d[i - k] if (0 <= i - k < n) else fill, n)
    out_v = _pimap(lambda i: 0 <= i - k < n, n)
    return Series(MaskedArray(out_d, out_v), self.name)

  def diff(self, periods=1):
    return self - self.shift(periods)

  def pct_change(self, periods=1):
    prev = self.shift(periods)
    return (self - prev) / prev

  def isin(self, values):
    target = values.values if isinstance(values, Series) else values
    if isinstance(target, MaskedArray):
      target = target.dropna()
    if isinstance(self.values, MaskedArray):
      hits = _pmap(lambda x: x in target, self.values.data)
      return Series(hits & self.values.valid, self.name)
    return Series(_pmap(lambda x: x in target, self.values), self.name)

  def rolling(self, window):
    return Rolling(self, window)

  def ewm(self, alpha=0.5):
    return EWM(self, alpha)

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
  key_name: str = ""
  group_keys: Any = None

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

  def var(self, col_name: str, ddof=1):
    col = self.frame.table.columns[col_name]
    if isinstance(col, MaskedArray):
      x = col.data.astype(np.float64)
      mask = col.valid if self.key_valid is None else (col.valid & self.key_valid)
    else:
      x = col.astype(np.float64)
      mask = self.key_valid
    ones = np.ones(len(self.keys), dtype=np.int64)
    s1 = scatter_reduce(self.n_groups, self.keys, x, op="add", where=mask)
    s2 = scatter_reduce(self.n_groups, self.keys, x * x, op="add", where=mask)
    c = scatter_reduce(self.n_groups, self.keys, ones, op="add", where=mask).astype(np.float64)
    mean = s1 / c
    denom = c - ddof
    return np.where(denom > 0.0, np.maximum(s2 - s1 * mean, 0.0) / denom, np.nan)

  def std(self, col_name: str, ddof=1):
    return np.sqrt(self.var(col_name, ddof=ddof))

  def _dispatch_agg(self, col_name: str, op: str):
    if op == "sum":
      return self.sum(col_name)
    if op == "mean":
      return self.mean(col_name)
    if op == "min":
      return self.min(col_name)
    if op == "max":
      return self.max(col_name)
    if op == "prod":
      return self.prod(col_name)
    if op == "count":
      return self.count(col_name)
    if op == "var":
      return self.var(col_name)
    if op == "std":
      return self.std(col_name)
    raise ValueError(f"unsupported groupby aggregation {op!r}")

  def agg(self, spec: dict[str, Any]):
    """Run multiple aggregations into one :class:`DataFrame` (sibling scatters fuse).

    ``spec`` maps either ``col_name -> op_name`` (e.g. ``{"salary": "mean"}``)
    or ``out_name -> (col_name, op_name)`` (e.g. ``{"avg_sal": ("salary", "mean")}``).
    """
    cols: dict[str, Any] = {}
    if self.group_keys is not None and self.key_name:
      cols = {self.key_name: self.group_keys}
    for out_k, target in spec.items():
      if isinstance(target, tuple):
        col_name, op_name = target
        cols = {**cols, out_k: self._dispatch_agg(col_name, op_name)}
      else:
        cols = {**cols, out_k: self._dispatch_agg(out_k, target)}
    return DataFrame(Table(cols))

  def transform(self, col_name: str, op: str = "mean"):
    """Broadcast a group aggregation back to the original row index."""
    agg_vals = self._dispatch_agg(col_name, op)
    n_rows = len(self.keys)
    n_grp = len(agg_vals)
    if self.key_valid is not None:
      if n_grp == 0:
        return Series(
          MaskedArray(np.zeros(n_rows, dtype=agg_vals.dtype), np.zeros(n_rows, dtype=np.bool_)),
          col_name,
        )
      safe_keys = np.where(self.key_valid, self.keys, 0)
      return Series(MaskedArray(agg_vals[safe_keys], self.key_valid), col_name)
    if n_grp == 0:
      return Series(np.zeros(n_rows, dtype=agg_vals.dtype), col_name)
    return Series(agg_vals[self.keys], col_name)


@dataclass(frozen=True)
class _ILoc:
  """Positional row indexer (``df.iloc[start:stop]`` or ``df.iloc[indices]``)."""

  __parakeet_record__ = True

  frame: DataFrame

  def __getitem__(self, idx):
    return DataFrame(self.frame.table.take(idx))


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

  @property
  def iloc(self) -> _ILoc:
    return _ILoc(self)

  def __len__(self):
    return len(self.table)

  def __contains__(self, name):
    return name in self.table

  def __iter__(self):
    return iter(self.table)

  def __getitem__(self, key):
    if isinstance(key, str):
      return Series(self.table.columns[key], key)
    if isinstance(key, (list, tuple)):
      return DataFrame(Table({k: self.table.columns[k] for k in key}))
    if isinstance(key, Series):
      return DataFrame(self.table.filter(key.values))
    return DataFrame(self.table.filter(key))

  def head(self, n=5):
    return DataFrame(self.table.take(slice(0, n)))

  def tail(self, n=5):
    start = len(self.table) - n
    return DataFrame(self.table.take(slice(start if start > 0 else 0, None)))

  def filter(self, mask):
    m = mask.values if isinstance(mask, Series) else mask
    return DataFrame(self.table.filter(m))

  def select(self, *names: str):
    return DataFrame(self.table.select(*names))

  def drop(self, columns):
    if isinstance(columns, str):
      return DataFrame(self.table.drop(columns))
    return DataFrame(Table({k: v for k, v in self.table.columns.items() if k not in columns}))

  def rename(self, columns: dict[str, str]):
    return DataFrame(self.table.rename(columns))

  def assign(self, **cols):
    cur = self.table
    for k, v in cols.items():
      cur = cur.with_column(k, v.values if isinstance(v, Series) else v)
    return DataFrame(cur)

  def dropna(self, subset=None):
    names = self.table.column_names if subset is None else subset
    keep = np.ones(len(self.table), dtype=np.bool_)
    for name in names:
      col = self.table.columns[name]
      if isinstance(col, MaskedArray):
        keep = keep & col.valid
      elif not isinstance(col, RaggedArray) and col.dtype.kind == "f":
        keep = keep & np.logical_not(np.isnan(col))
    return DataFrame(self.table.filter(keep))

  def fillna(self, value):
    if isinstance(value, dict):
      return DataFrame(
        Table({k: (Series(v, k).fillna(value[k]).values if k in value else v) for k, v in self.table.columns.items()})
      )
    return DataFrame(
      Table(
        {
          k: (v if isinstance(v, RaggedArray) else Series(v, k).fillna(value).values)
          for k, v in self.table.columns.items()
        }
      )
    )

  def sort_values(self, by: str, ascending=True):
    order = self[by].argsort(ascending=ascending)
    return DataFrame(self.table.take(order))

  def nlargest(self, n: int, columns: str):
    return self.sort_values(columns, ascending=False).head(n)

  def nsmallest(self, n: int, columns: str):
    return self.sort_values(columns, ascending=True).head(n)

  def groupby(self, key_col: str, n_groups=None):
    raw = self.table.columns[key_col]
    key_valid = raw.valid if isinstance(raw, MaskedArray) else None
    raw_k = raw.data if isinstance(raw, MaskedArray) else raw
    if n_groups is not None:
      return GroupBy(self, raw_k, n_groups, key_valid, key_col, None)
    # Arbitrary integer keys: encode into dense 0..K-1 via np.unique(return_inverse=True)
    if key_valid is not None:
      clean_keys = raw_k[key_valid]
      u_keys = np.unique(clean_keys)
      pos = np.searchsorted(u_keys, raw_k)
      m = len(u_keys)
      inv = np.where(key_valid & (pos < m), pos, 0)
      return GroupBy(self, inv, m, key_valid, key_col, u_keys)
    u_keys, inv = np.unique(raw_k, return_inverse=True)
    return GroupBy(self, inv, len(u_keys), None, key_col, u_keys)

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

  def merge(self, right: DataFrame, on: str, how: str = "left", suffixes=("_x", "_y")):
    """Compiled keyed join (``how='left'`` or ``how='inner'``) on unique right keys.

    Lowers cleanly onto ``np.argsort`` + ``np.searchsorted`` + ``IndexMap``
    (plus ``IndexFilter`` for inner joins), working inside ``@par.jit`` with
    numeric, ``MaskedArray``, and ``RaggedArray`` payload columns.
    """
    if how != "left" and how != "inner":
      raise ValueError(f"merge() supports how='left' or 'inner', got {how!r}")
    lk = self.table.columns[on]
    rk = right.table.columns[on]
    lk_raw = lk.data if isinstance(lk, MaskedArray) else lk
    lk_ok = lk.valid if isinstance(lk, MaskedArray) else None
    rk_raw = rk.data if isinstance(rk, MaskedArray) else rk
    rk_ok = rk.valid if isinstance(rk, MaskedArray) else None

    # Filter out null right keys before sorting so null payload slots never shadow valid keys
    if rk_ok is not None:
      valid_r_rows = np.nonzero(rk_ok)[0]
      rk_valid_vals = rk_raw[valid_r_rows]
      order_v = np.argsort(rk_valid_vals)
      rk_sorted = rk_valid_vals[order_v]
      right_orig = valid_r_rows[order_v]
    else:
      right_orig = np.argsort(rk_raw)
      rk_sorted = rk_raw[right_orig]
    m = len(rk_sorted)
    pos = np.searchsorted(rk_sorted, lk_raw)
    if m == 0:
      matched = np.zeros(len(lk_raw), dtype=np.bool_)
    else:
      in_bounds = pos < m
      safe_pos = np.where(in_bounds, pos, 0)
      matched = in_bounds & (rk_sorted[safe_pos] == lk_raw)
      if lk_ok is not None:
        matched = matched & lk_ok

    lcols = self.table.columns
    rcols = right.table.columns
    overlap = {k for k in rcols if k != on and k in lcols}

    if how == "inner":
      left_kept = self.table.filter(matched)
      cols = {((k + suffixes[0]) if k in overlap else k): v for k, v in left_kept.columns.items()}
      if m == 0:
        empty_idx = np.zeros(0, dtype=np.int64)
        for name, rcol in rcols.items():
          if name != on:
            out_name = (name + suffixes[1]) if name in overlap else name
            cols = {**cols, out_name: rcol[empty_idx]}
        return DataFrame(Table(cols))
      r_kept_idx = right_orig[pos[matched]]
      for name, rcol in rcols.items():
        if name != on:
          out_name = (name + suffixes[1]) if name in overlap else name
          cols = {**cols, out_name: rcol[r_kept_idx]}
      return DataFrame(Table(cols))

    # Left join: keep all left rows, mask unmatched right payload columns
    cols = {((k + suffixes[0]) if k in overlap else k): v for k, v in lcols.items()}
    if m == 0:
      n_left = len(lk_raw)
      for name, rcol in rcols.items():
        if name != on:
          out_name = (name + suffixes[1]) if name in overlap else name
          base = rcol.data if isinstance(rcol, MaskedArray) else rcol
          if isinstance(base, RaggedArray):
            empty_rag = RaggedArray(np.empty(0, dtype=base.values.dtype), np.zeros(n_left + 1, dtype=np.int64))
            cols = {**cols, out_name: MaskedArray(empty_rag, matched)}
          else:
            cols = {**cols, out_name: MaskedArray(np.zeros(n_left, dtype=base.dtype), matched)}
      return DataFrame(Table(cols))

    safe_pos = np.where(pos < m, pos, 0)
    right_idx = right_orig[safe_pos]
    for name, rcol in rcols.items():
      if name != on:
        out_name = (name + suffixes[1]) if name in overlap else name
        gathered = rcol[right_idx]
        if isinstance(gathered, MaskedArray):
          cols = {**cols, out_name: MaskedArray(gathered.data, gathered.valid & matched)}
        else:
          cols = {**cols, out_name: MaskedArray(gathered, matched)}
    return DataFrame(Table(cols))

  def __arrow_c_array__(self, requested_schema=None):
    return self.table.__arrow_c_array__(requested_schema=requested_schema)

  def __arrow_c_stream__(self, requested_schema=None):
    return self.table.__arrow_c_stream__(requested_schema=requested_schema)


def concat(objs) -> DataFrame | Series:
  """Concatenate a sequence of :class:`DataFrame`s or :class:`Series` along axis 0."""
  seq = tuple(objs)
  if not seq:
    raise ValueError("concat() requires at least one DataFrame or Series")
  first = seq[0]
  if isinstance(first, DataFrame):
    return DataFrame(_arrow._concat_columns([o.table for o in seq]))
  if isinstance(first, Series):
    return Series(_arrow._concat_columns([o.values for o in seq]), first.name)
  raise TypeError(f"concat() expects DataFrame or Series objects, got {type(first).__name__}")


def _is_missing_scalar(item: Any) -> bool:
  if item is None:
    return True
  if isinstance(item, (float, np.floating)):
    return bool(np.isnan(item))
  return type(item).__name__ == "NAType"


def _import_pandas_column(col: Any) -> np.ndarray | MaskedArray | RaggedArray:
  """Import a single pandas 2.x or 3+ Series / column with zero-copy Arrow when available."""
  if hasattr(col, "__arrow_c_array__"):
    return _arrow.from_arrow(col)
  ext = getattr(col, "array", None)
  if ext is not None:
    if hasattr(ext, "__arrow_c_array__"):
      return _arrow.from_arrow(ext)
    # pandas 2.x ArrowExtensionArray / ArrowStringArray expose _pa_array (avoiding _data FutureWarning)
    pa_arr = getattr(ext, "_pa_array", None)
    if pa_arr is not None and (hasattr(pa_arr, "__arrow_c_array__") or hasattr(pa_arr, "__arrow_c_stream__")):
      return _arrow.from_arrow(pa_arr)
    # pandas 2.x nullable BaseMaskedArray (IntegerArray, FloatingArray, BooleanArray)
    if hasattr(ext, "_mask") and hasattr(ext, "_data"):
      data = np.asarray(ext._data)
      valid = ~np.asarray(ext._mask, dtype=np.bool_)
      if data.dtype.kind in "biuf":
        return MaskedArray(data, valid) if not bool(valid.all()) else data
  arr = np.asarray(col)
  if arr.dtype.kind in "biuf":
    return arr
  # pandas 2.x object/string columns -> RaggedArray[uint8] (or MaskedArray(RaggedArray[uint8]))
  if arr.dtype == object or arr.dtype.kind in "SU":
    seq: list[np.ndarray] = []
    valid_list: list[bool] = []
    has_null = False
    for item in arr:
      if _is_missing_scalar(item):
        has_null = True
        valid_list.append(False)
        seq.append(np.empty(0, dtype=np.uint8))
      elif isinstance(item, bytes):
        valid_list.append(True)
        seq.append(np.frombuffer(item, dtype=np.uint8).copy())
      elif isinstance(item, str):
        valid_list.append(True)
        seq.append(np.frombuffer(item.encode("utf-8"), dtype=np.uint8).copy())
      else:
        raise TypeError(f"unsupported object column element of type {type(item).__name__}")
    rag = (
      RaggedArray.from_sequences(seq) if seq else RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64))
    )
    if has_null:
      return MaskedArray(rag, np.asarray(valid_list, dtype=np.bool_))
    return rag
  raise TypeError(f"unsupported pandas column dtype {arr.dtype!r}")


def from_pandas(obj: Any) -> Series | DataFrame:
  """Import a pandas ``Series`` or ``DataFrame`` (zero-copy via Arrow on pandas 3+,
  with nullable ExtensionArray / string / NumPy adapter on pandas 2.x)."""
  if isinstance(obj, (Series, DataFrame)):
    return obj
  if isinstance(obj, Table):
    return DataFrame(obj)
  if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
    imported = _arrow.from_arrow(obj)
    if isinstance(imported, Table):
      return DataFrame(imported)
    return Series(imported, name=str(getattr(obj, "name", "") or ""))
  # Capability-detected fallback for pandas 2.x DataFrames / Series
  if hasattr(obj, "columns") and hasattr(obj, "__getitem__"):
    cols = {str(c): _import_pandas_column(obj[c]) for c in obj.columns}
    return DataFrame(Table(cols))
  if hasattr(obj, "array") or hasattr(obj, "__array__"):
    return Series(_import_pandas_column(obj), name=str(getattr(obj, "name", "") or ""))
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


def api_info() -> dict[str, str]:
  """Return the pandas API baseline and compatibility contract."""
  return dict(API_BASELINE)


def supported() -> dict[str, str]:
  """Return supported tabular / pandas-style operations and their underlying primitives."""
  return dict(SUPPORTED_OPERATIONS)


def unsupported() -> dict[str, str]:
  """Return pandas features not supported in Parakeet, with explanations."""
  return dict(UNSUPPORTED_OPERATIONS)


__all__ = [
  "API_BASELINE",
  "SUPPORTED_OPERATIONS",
  "UNSUPPORTED_OPERATIONS",
  "DataFrame",
  "EWM",
  "GroupBy",
  "Rolling",
  "Series",
  "api_info",
  "concat",
  "from_pandas",
  "supported",
  "to_pandas",
  "unsupported",
]
