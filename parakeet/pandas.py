"""Thin pandas library adapter over :mod:`parakeet.arrow` and core ``Index*`` operators.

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
from .encoded import EncodedArray, _ragged_matches
from .index import FrozenHashTable
from .lib.adverbs import imap as _pimap
from .lib.adverbs import map as _pmap
from .lib.adverbs import scan as _pscan
from .lib.adverbs import scatter_reduce
from .lib.index_lib import scatter_permutation as _scatter_perm
from .lib.table_expressions import register_expressions
from .ragged import RaggedArray
from .table_index import (
  RangeAxis,
  RowLabels,
  from_index,
  gather_numeric,
  matching_extent,
  range_labels,
  same_rows,
  shared_labels,
  to_index,
)

API_BASELINE: dict[str, str] = {
  "library": "pandas",
  "target_api": "pandas 2.2+ / 3.x (pandas 3.0 Copy-on-Write & Arrow-first canonical semantics)",
  "semantics": "Immutable Copy-on-Write transforms (no inplace=True), ddof=1 default for var/std, Arrow-native MaskedArray nulls",
  "version_strategy": "Protocol-first Arrow PyCapsule boundary on pandas 3+ with capability-detected ExtensionArray/NumPy adapter on pandas 2.x",
}

SUPPORTED_OPERATIONS: dict[str, str] = {
  "Labeled Series arithmetic": "Outer-align numeric columns on scalar or multi-level labels, including duplicate keys; comparisons require identical labels.",
  "Series arithmetic & comparisons": "+, -, *, /, //, %, **, &, |, ~, <, <=, >, >=, ==, !=, abs(), clip(), between(), where(), mask(), replace(), round(), astype(), map(), apply(), plus any NumPy ufunc (np.log, np.where, ...) via __array__ -> IndexMap",
  "Series reductions & order stats": "sum(), mean(), min(), max(), count(), std(ddof=1), var(ddof=1), any(), all(), idxmin(), idxmax(), median(), quantile(q), corr(other)",
  "Series null handling": "isna()/isnull(), notna()/notnull(), fillna(value), ffill(), bfill(), interpolate(), dropna() -> IndexMap / IndexScan / IndexFilter",
  "Series transforms & windows": "shift(), diff(), pct_change(), isin(), cumsum(), cumprod(), cummax(), cummin(), expanding().{sum,mean,min,max}(), rolling(w).{sum,mean,min,max,var,std}(), ewm(alpha|span|halflife|com).{mean (parallel scan),var,std}()",
  "Series string & datetime accessors": "str.{len,startswith,endswith,contains,lower,upper}() over RaggedArray[uint8]; dt.{year,month,day,dayofweek,weekday,dayofyear,quarter,hour,minute,second,microsecond,nanosecond,is_leap_year} over naive datetime64/Arrow timestamps -> IndexMap",
  "Series sorting, ranking & binning": "sort_values(), argsort(), rank(), nlargest(), nsmallest(), unique(), nunique(), value_counts() (numeric and string), cut(x, bins), qcut(x, q)",
  "DataFrame column & row ops": "df['col'], df.col, df[['a', 'b']], df[mask], df['new'] = expr, df.loc[...], df.iloc[...], shape, copy(), head(), tail(), select(), assign(k=val_or_fn), pipe(), apply(axis=0|1), describe(), corr(), reset_index(), drop(), drop_duplicates(), rename(), dropna(), fillna(), sort_values(), nlargest(), nsmallest(), len(df), 'col' in df, iter(df)",
  "DataFrame GroupBy aggregations": "df.groupby(key_or_keys, n_groups=None, as_index=True) (numeric or string keys, single or multi-key) with sum()/mean()/min()/max()/prod()/count()/size()/var()/std()/first()/last()/nunique()/agg()/transform()/apply(); pivot_table()",
  "Joins & concatenation": "df.merge(right, on=..., how='left'|'inner') & pd.merge(...) (numeric or string keys), merge_asof(left, right, on=...), df.join_lookup(key_col, index, default=0), pd.concat(objs)",
  "pandas / Arrow interop": "Direct pd.Categorical/pd.DataFrame/pd.Series args & pd.* module calls in @par.jit, from_pandas(), to_pandas(), __arrow_c_array__, __arrow_c_stream__",
}

UNSUPPORTED_OPERATIONS: dict[str, str] = {
  "Null or mixed-type index levels": "Use homogeneous non-null label levels. MultiIndex arithmetic requires matching level names and order.",
  "inplace=True mutations": "Follows pandas 3.0 Copy-on-Write semantics; df['col'] = expr rebinds locally inside @par.jit (return the updated DataFrame)",
  "Arbitrary Python object columns": "Only numeric, bool, naive datetime64/timestamp, MaskedArray, and RaggedArray[uint8] (UTF-8 bytes) columns are supported",
  "Timezone-aware datetime / Period / Timedelta": "Convert timezone-aware timestamps to UTC naive datetime64 or int64 epoch units before @par.jit",
  "String regex & locale collation": "Use s.str.{len,startswith,endswith,contains,lower,upper} or byte-level RaggedArray[uint8] kernels",
  "Dynamic runtime df.query() / df.eval()": "Column expressions require a compile-time string",
  "Data-dependent output column schemas": "Dynamic pivot keys produce a PivotTable; explicit static categories produce named DataFrame columns",
  "rolling / expanding custom Python UDFs": "Use rolling(w).{sum,mean,min,max,var,std}(), expanding().{sum,mean,min,max}(), ewm().{mean,var,std}(), or par.imap / par.scan directly",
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


def _rag_prefix64(vals, offs, i):
  s = np.int64(offs[i])
  e = np.int64(offs[i + 1])
  acc = np.uint64(0)
  for k in range(8):
    pos = s + k
    if pos < e:
      b = np.uint64(vals[pos])
    else:
      b = np.uint64(0)
    acc = (acc << np.uint64(8)) | b
  return acc


def _rag_cmp(vals, offs, i, j):
  si = np.int64(offs[i])
  ei = np.int64(offs[i + 1])
  sj = np.int64(offs[j])
  ej = np.int64(offs[j + 1])
  li = ei - si
  lj = ej - sj
  m = li if li < lj else lj
  res = 0
  for k in range(m):
    if res == 0:
      bi = vals[si + k]
      bj = vals[sj + k]
      if bi < bj:
        res = -1
      elif bi > bj:
        res = 1
  if res == 0:
    if li < lj:
      res = -1
    elif li > lj:
      res = 1
  return res


def _argsort_ragged(rag: RaggedArray):
  """Exact lexicographic argsort of a ``RaggedArray[uint8]`` (UTF-8 string column)."""
  n = len(rag)
  if n == 0:
    return np.empty(0, dtype=np.int64)
  vals = rag.values
  offs = rag.offsets
  p64 = _pimap(lambda i: _rag_prefix64(vals, offs, i), (n,))
  order = np.argsort(p64, kind="mergesort").copy()
  run_start = 0
  while run_start < n:
    pk = p64[order[run_start]]
    run_end = run_start + 1
    while run_end < n and p64[order[run_end]] == pk:
      run_end = run_end + 1
    if run_end - run_start > 1:
      for a in range(run_start + 1, run_end):
        key_idx = order[a]
        j = a - 1
        while j >= run_start and _rag_cmp(vals, offs, order[j], key_idx) > 0:
          order[j + 1] = order[j]
          j = j - 1
        order[j + 1] = key_idx
    run_start = run_end
  return order


def _tail_start(length, n):
  if n < 0:
    return -n if -n < length else length
  if n == 0:
    return length
  return length - n if length > n else 0


def _stable_argsort(vals, ascending=True):
  if ascending:
    return np.argsort(vals, kind="mergesort")
  if vals.dtype.kind == "f":
    return np.argsort(-vals, kind="mergesort")
  order = np.argsort(vals, kind="mergesort")
  n = len(vals)
  rev = np.empty(n, dtype=np.int64)
  for i in range(n):
    rev[i] = order[n - 1 - i]
  run_start = 0
  while run_start < n:
    v0 = vals[rev[run_start]]
    run_end = run_start + 1
    while run_end < n and vals[rev[run_end]] == v0:
      run_end += 1
    if run_end - run_start > 1:
      lo = run_start
      hi = run_end - 1
      while lo < hi:
        tmp = rev[lo]
        rev[lo] = rev[hi]
        rev[hi] = tmp
        lo += 1
        hi -= 1
    run_start = run_end
  return rev


def _merge_match_indices(lk_raw, rk_raw, lk_ok, rk_ok):
  """Compute ``(matched_bool, right_row_idx, n_valid_right)`` for a keyed left/inner join.

  Uses an O(1) direct LUT via ``scatter_reduce(..., op='min')`` whenever both key
  columns are integers of matching signedness and the right-key span fits within
  ``_DENSE_INT_FACTORIZE_MAX_SPAN``, avoiding O(M log M) sorting and O(N log M)
  binary search while matching stable ``argsort`` + ``searchsorted(side='left')``
  first-occurrence semantics identically.
  """
  valid_r = rk_raw[rk_ok] if rk_ok is not None else rk_raw
  m = np.int64(len(valid_r))
  if m == 0:
    return np.zeros(len(lk_raw), dtype=np.bool_), np.zeros(len(lk_raw), dtype=np.int64), m

  if not isinstance(lk_raw, RaggedArray) and not isinstance(rk_raw, RaggedArray):
    if lk_raw.dtype.kind == rk_raw.dtype.kind and rk_raw.dtype.kind in "iu":
      # Widen before subtracting, including narrow integer keys. Flipping the
      # sign bit maps signed bounds into unsigned sort order, so even the span
      # from INT64_MIN to INT64_MAX can be tested without signed overflow.
      dtype = np.int64 if rk_raw.dtype.kind == "i" else np.uint64
      lo = np.min(valid_r).astype(dtype)
      hi = np.max(valid_r).astype(dtype)
      if rk_raw.dtype.kind == "i":
        sign = np.uint64(1 << 63)
        width = (hi.astype(np.uint64) ^ sign) - (lo.astype(np.uint64) ^ sign)
      else:
        width = hi - lo
      if width < np.uint64(_DENSE_INT_FACTORIZE_MAX_SPAN):
        span = width.astype(np.int64) + np.int64(1)
        rk = rk_raw if rk_raw.dtype == dtype else rk_raw.astype(dtype)
        lk = lk_raw if lk_raw.dtype == dtype else lk_raw.astype(dtype)
        safe_r = np.where(rk_ok, rk, lo) if rk_ok is not None else rk
        offsets = (safe_r - lo).astype(np.int64)
        right_rows = np.arange(len(rk), dtype=np.int64)
        lut = scatter_reduce(span, offsets, right_rows, op="min", where=rk_ok)
        in_bounds = (lk >= lo) & (lk <= hi)
        if lk_ok is not None:
          in_bounds = in_bounds & lk_ok
        hit = lut[(np.where(in_bounds, lk, lo) - lo).astype(np.int64)]
        matched = in_bounds & (hit < len(rk))
        return matched, np.where(matched, hit, np.int64(0)), m

  # Preserve the first valid row for duplicates on the sort path too.
  order = np.argsort(valid_r, kind="mergesort")
  rk_sorted = valid_r[order]
  right_orig = np.nonzero(rk_ok)[0][order] if rk_ok is not None else order
  pos = np.searchsorted(rk_sorted, lk_raw).copy()
  in_bounds = pos < m
  safe_pos = np.where(in_bounds, pos, 0)
  matched = in_bounds & (rk_sorted[safe_pos] == lk_raw)
  if lk_ok is not None:
    matched = matched & lk_ok
  right_idx = right_orig[safe_pos]
  return matched, right_idx, m


def _topk_indices(s: Series, k: int, *, largest: bool):
  """Return row indices of the top-``k`` largest or smallest elements of ``s`` (stable, NaNs/nulls last).

  A sampled threshold filters large numeric inputs in one pass. Sorting all
  candidates, including threshold ties, is exact whenever at least k survive.
  Use the full stable sort for small inputs or unhelpful samples.
  """
  n_total = len(s)
  if k <= 0 or n_total == 0:
    return np.empty(0, dtype=np.int64)
  k_eff = min(k, n_total)
  vals = s.values
  if (
    not isinstance(vals, RaggedArray)
    and not (isinstance(vals, MaskedArray) and isinstance(vals.data, RaggedArray))
    and k_eff <= 512
    and n_total >= 4096
    and n_total > 16 * k_eff
  ):
    raw = vals.data if isinstance(vals, MaskedArray) else vals
    valid = vals.valid if isinstance(vals, MaskedArray) else None
    step = n_total // 4096
    sample = raw[::step]
    if valid is not None:
      sample = sample[valid[::step]]
    ns = len(sample)
    if ns >= 64:
      # Only the cutoff is needed. Descending floats use the same NaNs-last
      # order as the final sort. Comparisons discard NaNs automatically, and
      # a NaN cutoff produces no candidates, triggering the full stable sort.
      margin = min(ns - 1, (k_eff * ns * 4) // n_total + 32)
      if largest and raw.dtype.kind == "f":
        cutoff = sample[np.argsort(-sample)[margin]]
      else:
        rank = ns - 1 - margin if largest else margin
        cutoff = sample[np.argsort(sample)[rank]]
      cand_mask = raw >= cutoff if largest else raw <= cutoff
      if valid is not None:
        cand_mask = cand_mask & valid
      cand_idx = np.nonzero(cand_mask)[0]
      if len(cand_idx) >= k_eff and len(cand_idx) <= n_total // 2:
        cand_ord = _stable_argsort(raw[cand_idx], ascending=not largest)
        return cand_idx[cand_ord[:k_eff]]
  order = s.argsort(ascending=not largest)
  return order[:k_eff]


def _unique_preserve_order(clean):
  """Return unique elements in order of first appearance (matching pandas Series.unique)."""
  n = len(clean)
  if n == 0:
    return clean
  if isinstance(clean, RaggedArray):
    order = _argsort_ragged(clean)
    vals = clean.values
    offs = clean.offsets
    is_first = np.zeros(n, dtype=np.bool_)
    is_first[0] = True
    for k in range(1, n):
      if _rag_cmp(vals, offs, order[k], order[k - 1]) != 0:
        is_first[k] = True
    keep_idx = np.sort(order[is_first])
    return clean[keep_idx]
  order = np.argsort(clean, kind="mergesort")
  sc = clean[order]
  is_first = np.zeros(n, dtype=np.bool_)
  is_first[0] = True
  if clean.dtype.kind == "f":
    for k in range(1, n):
      cur = sc[k]
      prev = sc[k - 1]
      is_first[k] = (cur != prev) and not (np.isnan(cur) and np.isnan(prev))
  else:
    for k in range(1, n):
      is_first[k] = sc[k] != sc[k - 1]
  keep_idx = np.sort(order[is_first])
  return clean[keep_idx]


def _factorize_composite_columns(cols, *, keep_null_group: bool):
  """Collision-free lexicographic tuple factorization across an arbitrary number of columns.

  Uses an O(N) parallel dense bucket path via ``scatter_reduce(..., op='min')``
  whenever the composite key space fits within ``_DENSE_INT_FACTORIZE_MAX_SPAN``,
  and falls back to exact lexicographic sorting with overflow-proof intermediate
  compression for wider key spaces (#447).

  Returns ``(codes_int64, n_groups, first_pos_by_group, key_valid_or_None)``.
  """
  n = len(cols[0])
  codes = np.zeros(n, dtype=np.int64)
  key_valid = None
  code_bound = np.int64(1)
  col_idx = 0
  for col in cols:
    uk, ck, kv = _factorize_column(col)
    m_k = len(uk)
    if keep_null_group:
      if kv is not None:
        ck = np.where(kv, ck, m_k)
        stride = np.int64(m_k + 1)
      else:
        stride = np.int64(max(m_k, 1))
    else:
      if kv is not None:
        key_valid = kv if key_valid is None else (key_valid & kv)
      stride = np.int64(max(m_k, 1))
    if col_idx == 0:
      codes = ck.astype(np.int64)
      code_bound = stride
    else:
      # The first column is already dense. For subsequent columns,
      # compress the observed prefixes before the product grows too large.
      if col_idx >= 2 and code_bound > np.int64(_DENSE_INT_FACTORIZE_MAX_SPAN) // stride:
        uk_prev, codes = _factorize_int_array(codes)
        code_bound = np.int64(max(len(uk_prev), 1))
      codes = codes * stride + ck.astype(np.int64)
      code_bound = code_bound * stride
    col_idx = col_idx + 1

  if n == 0:
    return codes, 0, np.empty(0, dtype=np.int64), key_valid

  # The smallest row index in each occupied bucket identifies the group.
  if code_bound <= np.int64(_DENSE_INT_FACTORIZE_MAX_SPAN):
    row_idx = np.arange(n, dtype=np.int64)
    if not keep_null_group and key_valid is not None:
      first_all = scatter_reduce(code_bound, codes, row_idx, op="min", where=key_valid)
    else:
      first_all = scatter_reduce(code_bound, codes, row_idx, op="min")
    present = first_all < n
    first_pos = first_all[present]
    n_groups = len(first_pos)
    if n_groups == code_bound:
      if not keep_null_group and key_valid is not None:
        inv = np.where(key_valid, codes, np.int64(0))
      else:
        inv = codes
      return inv, n_groups, first_pos, key_valid
    lut = np.cumsum(present.astype(np.int64)) - np.int64(1)
    if not keep_null_group and key_valid is not None:
      inv = np.where(key_valid, lut[codes], np.int64(0))
    else:
      inv = lut[codes]
    return inv, n_groups, first_pos, key_valid

  if not keep_null_group and key_valid is not None:
    valid_idx = np.nonzero(key_valid)[0]
    nv = len(valid_idx)
    if nv == 0:
      return np.zeros(n, dtype=np.int64), 0, np.empty(0, dtype=np.int64), key_valid
    v_codes = codes[valid_idx]
    order = np.argsort(v_codes, kind="mergesort")
    sv = v_codes[order]
    is_new = (
      np.concatenate((np.ones(1, dtype=np.bool_), sv[1:] != sv[:-1]), axis=0) if nv > 1 else np.ones(1, dtype=np.bool_)
    )
    grp_sorted = np.cumsum(is_new.astype(np.int64)) - np.int64(1)
    sorted_orig = valid_idx[order]
    inv = scatter_reduce(n, sorted_orig, grp_sorted, op="add")
    first_pos = sorted_orig[is_new]
    return inv, len(first_pos), first_pos, key_valid
  order = np.argsort(codes, kind="mergesort")
  sc = codes[order]
  is_new = (
    np.concatenate((np.ones(1, dtype=np.bool_), sc[1:] != sc[:-1]), axis=0) if n > 1 else np.ones(1, dtype=np.bool_)
  )
  grp_sorted = np.cumsum(is_new.astype(np.int64)) - np.int64(1)
  inv = _scatter_perm(order, grp_sorted)
  first_pos = order[is_new]
  return inv, len(first_pos), first_pos, key_valid


def _encode_index_pair(left, right, nl, nr):
  """Encode two RowLabels/RangeAxis objects into collision-free comparable int64 codes."""
  if left is None or isinstance(left, RangeAxis):
    left = range_labels(nl)
  if right is None or isinstance(right, RangeAxis):
    right = range_labels(nr)
  if len(left.levels) != len(right.levels) or (len(left.levels) > 1 and left.names != right.names):
    raise ValueError("alignment needs matching MultiIndex levels and names")
  codes = np.zeros(nl + nr, dtype=np.int64)
  first = True
  for a, b in zip(left.levels, right.levels):
    if isinstance(a, RaggedArray) != isinstance(b, RaggedArray):
      raise TypeError("mixed string and numeric index levels require explicit conversion")
    both = _concat_dense_or_ragged((a, b))
    keys, level_codes, _ = _factorize_column(both)
    stride = max(1, len(keys))
    if first:
      codes = level_codes.astype(np.int64)
      first = False
    else:
      _, prev = _factorize_int_array(codes)
      codes = prev * stride + level_codes.astype(np.int64)
  return codes[:nl], codes[nl:]


def _align_series_to_index(target_index, target_len, series, *, require_exact: bool):
  """Align ``series`` onto ``target_index`` by row label (#448)."""
  src_vals = series.values
  nr = len(src_vals)
  is_float_nd = not isinstance(src_vals, (MaskedArray, RaggedArray)) and src_vals.dtype.kind == "f"
  # Two default RangeAxis/None indices have sorted labels 0..target_len-1 and 0..nr-1:
  # never need argsort/searchsorted (avoids dead-branch sort IR and atomic scatters).
  if (target_index is None or isinstance(target_index, RangeAxis)) and (
    series.index is None or isinstance(series.index, RangeAxis)
  ):
    if matching_extent(target_len, nr):
      return src_vals
    if require_exact:
      if target_len != nr:
        raise ValueError("Unalignable boolean Series provided as indexer")
      return src_vals
    if target_len == nr:
      if is_float_nd or isinstance(src_vals, (MaskedArray, RaggedArray)):
        return src_vals
      return MaskedArray.from_array(src_vals)
    idx = np.arange(target_len, dtype=np.int64)
    matched = idx < nr
    if isinstance(src_vals, RaggedArray):
      if not np.all(matched):
        raise ValueError("cannot assign unaligned string Series with missing target labels")
      return src_vals[idx]
    if isinstance(src_vals, MaskedArray) and isinstance(src_vals.data, RaggedArray):
      if not np.all(matched):
        raise ValueError("cannot assign unaligned string Series with missing target labels")
      return MaskedArray(src_vals.data[idx], src_vals.valid[idx])
    if is_float_nd:
      if nr == 0:
        return np.full(target_len, np.nan, dtype=src_vals.dtype)
      safe = np.minimum(idx, nr - 1)
      return np.where(matched, src_vals[safe], np.nan)
    rows = np.where(matched, idx, nr)
    return gather_numeric(src_vals, rows)
  if (
    isinstance(target_index, RowLabels)
    and isinstance(series.index, RowLabels)
    and shared_labels(target_index, series.index)
  ):
    return src_vals
  if same_rows(target_index, series.index, target_len, nr):
    if require_exact or is_float_nd or isinstance(src_vals, (MaskedArray, RaggedArray)):
      return src_vals
    return MaskedArray.from_array(src_vals)
  lhs, rhs = _encode_index_pair(target_index, series.index, target_len, nr)
  if nr == 0:
    if require_exact and target_len > 0:
      raise ValueError("Unalignable boolean Series provided as indexer")
    if require_exact:
      return src_vals
    if isinstance(src_vals, RaggedArray):
      if target_len > 0:
        raise ValueError("cannot assign unaligned string Series with missing target labels")
      return src_vals
    if isinstance(src_vals, MaskedArray) and isinstance(src_vals.data, RaggedArray):
      if target_len > 0:
        raise ValueError("cannot assign unaligned string Series with missing target labels")
      return src_vals
    if is_float_nd:
      return np.full(target_len, np.nan, dtype=src_vals.dtype)
    return gather_numeric(src_vals, np.zeros(target_len, dtype=np.int64))
  r_ord = np.argsort(rhs, kind="mergesort")
  rs = rhs[r_ord]
  if nr > 1 and np.any(rs[1:] == rs[:-1]):
    raise ValueError("cannot reindex on an axis with duplicate labels")
  pos = np.searchsorted(rs, lhs)
  safe_pos = np.minimum(pos, nr - 1)
  matched = (pos < nr) & (rs[safe_pos] == lhs)
  if require_exact:
    if target_len != nr or not np.all(matched):
      raise ValueError("Unalignable boolean Series provided as indexer")
    return src_vals[r_ord[safe_pos]]
  if is_float_nd:
    return np.where(matched, src_vals[r_ord[safe_pos]], np.nan)
  rows = np.where(matched, r_ord[safe_pos], nr)
  if isinstance(src_vals, RaggedArray):
    if not np.all(matched):
      raise ValueError("cannot assign unaligned string Series with missing target labels")
    return src_vals[r_ord[safe_pos]]
  if isinstance(src_vals, MaskedArray):
    if isinstance(src_vals.data, RaggedArray):
      if not np.all(matched):
        raise ValueError("cannot assign unaligned string Series with missing target labels")
      idx_rows = r_ord[safe_pos]
      return MaskedArray(src_vals.data[idx_rows], src_vals.valid[idx_rows])
    return gather_numeric(src_vals, rows)
  return gather_numeric(src_vals, rows)


def _factorize_ragged(rag: RaggedArray):
  """Sorted unique ``RaggedArray[uint8]`` and dense ``0..K-1`` int64 group codes."""
  n = len(rag)
  if n == 0:
    return rag[np.empty(0, dtype=np.int64)], np.empty(0, dtype=np.int64)
  order = _argsort_ragged(rag)
  vals = rag.values
  offs = rag.offsets
  codes = np.empty(n, dtype=np.int64)
  is_new = np.zeros(n, dtype=np.bool_)
  is_new[0] = True
  cur_id = np.int64(0)
  codes[order[0]] = cur_id
  for k in range(1, n):
    if _rag_cmp(vals, offs, order[k], order[k - 1]) != 0:
      cur_id = cur_id + np.int64(1)
      is_new[k] = True
    codes[order[k]] = cur_id
  uniq_idx = order[is_new]
  return rag[uniq_idx], codes


_DENSE_INT_FACTORIZE_MAX_SPAN = 65536


def _factorize_int_array(arr):
  """O(N) bounded-range dense integer factorization with exact ``np.unique`` fallback.

  Returns ``(unique_sorted_vals, codes_int64)`` matching ``np.unique(arr, return_inverse=True)``
  while avoiding O(N log N) sorting (and host-CPU sort fallback on GPU) whenever the key span
  ``max(arr) - min(arr) + 1 <= 65536``."""
  n = len(arr)
  if n == 0:
    return np.empty(0, dtype=arr.dtype), np.empty(0, dtype=np.int64)
  if arr.dtype.kind == "u":
    # Evaluate range and offset in native unsigned arithmetic BEFORE casting to int64
    # so uint64 values >= 2**63 never wrap negative.
    kmin_u = np.min(arr)
    kmax_u = np.max(arr)
    if kmax_u >= kmin_u and (kmax_u - kmin_u).astype(np.uint64) < np.uint64(_DENSE_INT_FACTORIZE_MAX_SPAN):
      span = (kmax_u - kmin_u).astype(np.int64) + 1
      shifted = (arr - kmin_u).astype(np.int64)
      ones = np.ones(n, dtype=np.int64)
      counts = scatter_reduce(span, shifted, ones, op="add")
      present = counts > 0
      u_off = np.nonzero(present)[0]
      uk = u_off.astype(arr.dtype) + kmin_u
      if len(u_off) == span:
        return uk, shifted
      lut = np.cumsum(present.astype(np.int64)) - 1
      return uk, lut[shifted]
  else:
    kmin = np.min(arr).astype(np.int64)
    kmax = np.max(arr).astype(np.int64)
    if (
      kmax >= kmin and kmin > -1_000_000_000 and kmax < 1_000_000_000 and (kmax - kmin) < _DENSE_INT_FACTORIZE_MAX_SPAN
    ):
      span = kmax - kmin + 1
      shifted = arr.astype(np.int64) - kmin
      ones = np.ones(n, dtype=np.int64)
      counts = scatter_reduce(span, shifted, ones, op="add")
      present = counts > 0
      u_off = np.nonzero(present)[0]
      uk = (u_off + kmin).astype(arr.dtype)
      if len(u_off) == span:
        return uk, shifted
      lut = np.cumsum(present.astype(np.int64)) - 1
      return uk, lut[shifted]
  uk, codes = np.unique(arr, return_inverse=True)
  return uk, codes.astype(np.int64)


def _factorize_column(col):
  """Factorize a numeric, ``MaskedArray``, or ``RaggedArray[uint8]`` column into ``(unique_vals, codes, valid_or_None)``."""
  if isinstance(col, MaskedArray):
    kv = col.valid
    raw = col.data
    if isinstance(raw, RaggedArray):
      valid_idx = np.nonzero(kv)[0]
      if len(valid_idx) == 0:
        empty_rag = RaggedArray(np.empty(0, dtype=raw.values.dtype), np.zeros(1, dtype=np.int64))
        return empty_rag, np.zeros(len(raw), dtype=np.int64), kv
      u_rag, v_codes = _factorize_ragged(raw[valid_idx])
      codes = np.zeros(len(raw), dtype=np.int64)
      for k in range(len(valid_idx)):
        codes[valid_idx[k]] = v_codes[k]
      return u_rag, codes, kv
    if raw.dtype.kind == "f":
      kv = kv & ~np.isnan(raw)
    if raw.dtype.kind in "iu":
      valid_vals = raw[kv]
      n_v = len(valid_vals)
      if n_v == 0:
        return np.empty(0, dtype=raw.dtype), np.zeros(len(raw), dtype=np.int64), kv
      if raw.dtype.kind == "u":
        kmin_u = np.min(valid_vals)
        kmax_u = np.max(valid_vals)
        if kmax_u >= kmin_u and (kmax_u - kmin_u).astype(np.uint64) < np.uint64(_DENSE_INT_FACTORIZE_MAX_SPAN):
          span = (kmax_u - kmin_u).astype(np.int64) + 1
          safe_raw = np.where(kv, raw, kmin_u)
          shifted_safe = (safe_raw - kmin_u).astype(np.int64)
          ones = np.ones(len(raw), dtype=np.int64)
          counts = scatter_reduce(span, shifted_safe, ones, op="add", where=kv)
          present = counts > 0
          u_off = np.nonzero(present)[0]
          uk = u_off.astype(raw.dtype) + kmin_u
          lut = np.cumsum(present.astype(np.int64)) - 1
          codes = np.where(kv, lut[shifted_safe], 0).astype(np.int64)
          return uk, codes, kv
      else:
        kmin = np.min(valid_vals).astype(np.int64)
        kmax = np.max(valid_vals).astype(np.int64)
        if (
          kmax >= kmin
          and kmin > -1_000_000_000
          and kmax < 1_000_000_000
          and (kmax - kmin) < _DENSE_INT_FACTORIZE_MAX_SPAN
        ):
          span = kmax - kmin + 1
          safe_raw_i64 = np.where(kv, raw.astype(np.int64), kmin)
          shifted_safe = safe_raw_i64 - kmin
          ones = np.ones(len(raw), dtype=np.int64)
          counts = scatter_reduce(span, shifted_safe, ones, op="add", where=kv)
          present = counts > 0
          u_off = np.nonzero(present)[0]
          uk = (u_off + kmin).astype(raw.dtype)
          lut = np.cumsum(present.astype(np.int64)) - 1
          codes = np.where(kv, lut[shifted_safe], 0).astype(np.int64)
          return uk, codes, kv
    uk = np.unique(raw[kv])
    m_k = len(uk)
    pos = np.searchsorted(uk, raw)
    codes = np.where(kv & (pos < m_k), pos, 0).astype(np.int64)
    return uk, codes, kv
  if isinstance(col, RaggedArray):
    u_rag, codes = _factorize_ragged(col)
    return u_rag, codes, None
  if col.dtype.kind == "f":
    kv = ~np.isnan(col)
    uk = np.unique(col[kv])
    m_k = len(uk)
    pos = np.searchsorted(uk, col)
    codes = np.where(kv & (pos < m_k), pos, 0).astype(np.int64)
    return uk, codes, kv
  if col.dtype.kind in "iu":
    uk, codes = _factorize_int_array(col)
    return uk, codes, None
  uk, codes = np.unique(col, return_inverse=True)
  return uk, codes.astype(np.int64), None


def _ms_unpack(x):
  if isinstance(x, MaskedScalar):
    return x.value, x.valid
  return x, x == x


@dataclass(frozen=True)
class MaskedScalar:
  """Null-propagating scalar wrapper used for nullable non-float columns in ``DataFrame.apply(axis=1)``."""

  __parakeet_record__ = True

  value: Any
  valid: Any

  def __add__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value + b, self.valid & vb)

  def __radd__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a + self.value, va & self.valid)

  def __sub__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value - b, self.valid & vb)

  def __rsub__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a - self.value, va & self.valid)

  def __mul__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value * b, self.valid & vb)

  def __rmul__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a * self.value, va & self.valid)

  def __truediv__(self, other):
    b, vb = _ms_unpack(other)
    ok = self.valid & vb
    return MaskedScalar(self.value / (b if ok else 1), ok)

  def __rtruediv__(self, other):
    a, va = _ms_unpack(other)
    ok = va & self.valid
    return MaskedScalar(a / (self.value if ok else 1), ok)

  def __floordiv__(self, other):
    b, vb = _ms_unpack(other)
    ok = self.valid & vb
    return MaskedScalar(self.value // (b if ok else 1), ok)

  def __rfloordiv__(self, other):
    a, va = _ms_unpack(other)
    ok = va & self.valid
    return MaskedScalar(a // (self.value if ok else 1), ok)

  def __mod__(self, other):
    b, vb = _ms_unpack(other)
    ok = self.valid & vb
    return MaskedScalar(self.value % (b if ok else 1), ok)

  def __rmod__(self, other):
    a, va = _ms_unpack(other)
    ok = va & self.valid
    return MaskedScalar(a % (self.value if ok else 1), ok)

  def __pow__(self, other):
    b, vb = _ms_unpack(other)
    ok = self.valid & vb
    return MaskedScalar(self.value ** (b if ok else 0), ok)

  def __rpow__(self, other):
    a, va = _ms_unpack(other)
    ok = va & self.valid
    return MaskedScalar(a ** (self.value if ok else 0), ok)

  def __neg__(self):
    return MaskedScalar(-self.value, self.valid)

  def __pos__(self):
    return MaskedScalar(+self.value, self.valid)

  def __abs__(self):
    return MaskedScalar(abs(self.value), self.valid)

  def __invert__(self):
    return MaskedScalar(~self.value, self.valid)

  def __lt__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value < b, self.valid & vb)

  def __le__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value <= b, self.valid & vb)

  def __gt__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value > b, self.valid & vb)

  def __ge__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value >= b, self.valid & vb)

  def __eq__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value == b, self.valid & vb)

  def __ne__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value != b, self.valid & vb)

  def __and__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value & b, self.valid & vb)

  def __rand__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a & self.value, va & self.valid)

  def __or__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value | b, self.valid & vb)

  def __ror__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a | self.value, va & self.valid)

  def __xor__(self, other):
    b, vb = _ms_unpack(other)
    return MaskedScalar(self.value ^ b, self.valid & vb)

  def __rxor__(self, other):
    a, va = _ms_unpack(other)
    return MaskedScalar(a ^ self.value, va & self.valid)

  def __float__(self):
    return float(self.value) if self.valid else np.nan


@dataclass(frozen=True)
class DatetimeAccessor:
  """Vectorized calendar accessor (``s.dt.*``) over a :class:`Series` of ``int64`` epoch nanoseconds."""

  __parakeet_record__ = True

  series: Series

  def _ns_and_valid(self):
    vals = self.series.values
    if isinstance(vals, MaskedArray):
      return vals.data.astype(np.int64), vals.valid
    return vals.astype(np.int64), None

  def _wrap(self, arr):
    _, valid = self._ns_and_valid()
    if valid is not None:
      return Series(MaskedArray(arr, valid), self.series.name, self.series.index)
    return Series(arr, self.series.name, self.series.index)

  def _civil(self):
    ns, _ = self._ns_and_valid()
    day_ns = np.int64(86_400_000_000_000)
    days = ns // day_ns
    rem_ns = ns % day_ns
    # Howard Hinnant's civil-from-days algorithm (exact proleptic Gregorian calendar)
    z = days + np.int64(719468)
    era = z // np.int64(146097)
    doe = z - era * np.int64(146097)
    yoe = (doe - doe // np.int64(1460) + doe // np.int64(36524) - doe // np.int64(146096)) // np.int64(365)
    y = yoe + era * np.int64(400)
    doy = doe - (np.int64(365) * yoe + yoe // np.int64(4) - yoe // np.int64(100))
    mp = (np.int64(5) * doy + np.int64(2)) // np.int64(153)
    day = doy - (np.int64(153) * mp + np.int64(2)) // np.int64(5) + np.int64(1)
    month = np.where(mp < np.int64(10), mp + np.int64(3), mp - np.int64(9))
    year = y + (month <= np.int64(2)).astype(np.int64)
    return year, month, day, days, rem_ns

  @property
  def year(self):
    year, _, _, _, _ = self._civil()
    return self._wrap(year)

  @property
  def month(self):
    _, month, _, _, _ = self._civil()
    return self._wrap(month)

  @property
  def day(self):
    _, _, day, _, _ = self._civil()
    return self._wrap(day)

  @property
  def dayofweek(self):
    _, _, _, days, _ = self._civil()
    return self._wrap((days + np.int64(3)) % np.int64(7))

  @property
  def weekday(self):
    return self.dayofweek

  @property
  def quarter(self):
    _, month, _, _, _ = self._civil()
    return self._wrap((month - np.int64(1)) // np.int64(3) + np.int64(1))

  @property
  def is_leap_year(self):
    year, _, _, _, _ = self._civil()
    leap = ((year % np.int64(4) == np.int64(0)) & (year % np.int64(100) != np.int64(0))) | (
      year % np.int64(400) == np.int64(0)
    )
    return self._wrap(leap)

  @property
  def dayofyear(self):
    year, month, day, _, _ = self._civil()
    leap = (
      ((year % np.int64(4) == np.int64(0)) & (year % np.int64(100) != np.int64(0)))
      | (year % np.int64(400) == np.int64(0))
    ).astype(np.int64)
    cum = (
      (np.int64(275) * month) // np.int64(9)
      - (np.int64(2) - leap) * ((month + np.int64(9)) // np.int64(12))
      + day
      - np.int64(30)
    )
    return self._wrap(cum)

  @property
  def hour(self):
    _, _, _, _, rem_ns = self._civil()
    return self._wrap(rem_ns // np.int64(3_600_000_000_000))

  @property
  def minute(self):
    _, _, _, _, rem_ns = self._civil()
    return self._wrap((rem_ns // np.int64(60_000_000_000)) % np.int64(60))

  @property
  def second(self):
    _, _, _, _, rem_ns = self._civil()
    return self._wrap((rem_ns // np.int64(1_000_000_000)) % np.int64(60))

  @property
  def microsecond(self):
    _, _, _, _, rem_ns = self._civil()
    return self._wrap((rem_ns // np.int64(1_000)) % np.int64(1_000_000))

  @property
  def nanosecond(self):
    _, _, _, _, rem_ns = self._civil()
    return self._wrap(rem_ns % np.int64(1_000))


@dataclass(frozen=True)
class StringAccessor:
  """Vectorized byte-level string accessor (``s.str.*``) over a :class:`Series` of :class:`~parakeet.RaggedArray`.

  ``str.len()`` returns UTF-8 byte lengths and ``str.lower()``/``str.upper()`` perform ASCII case folding.
  """

  __parakeet_record__ = True

  series: Series

  def _unwrap(self):
    vals = self.series.values
    if isinstance(vals, MaskedArray):
      return vals.data, vals.valid
    return vals, None

  def len(self):
    rag, valid = self._unwrap()
    lens = (rag.offsets[1:] - rag.offsets[:-1]).astype(np.int64)
    if valid is not None:
      return Series(MaskedArray(lens, valid), self.series.name, self.series.index)
    return Series(lens, self.series.name, self.series.index)

  def startswith(self, prefix: str):
    rag, valid = self._unwrap()
    offs = rag.offsets
    buf = rag.values
    p_bytes = prefix.encode("utf-8")
    p_len = len(p_bytes)
    n = len(offs) - 1

    def _check(i):
      lo = offs[i]
      hi = offs[i + 1]
      if hi - lo < p_len:
        return False
      for j in range(p_len):
        if buf[lo + j] != p_bytes[j]:
          return False
      return True

    hits = _pimap(_check, n)
    if valid is not None:
      return Series(MaskedArray(hits, valid), self.series.name, self.series.index)
    return Series(hits, self.series.name, self.series.index)

  def endswith(self, suffix: str):
    rag, valid = self._unwrap()
    offs = rag.offsets
    buf = rag.values
    s_bytes = suffix.encode("utf-8")
    s_len = len(s_bytes)
    n = len(offs) - 1

    def _check(i):
      lo = offs[i]
      hi = offs[i + 1]
      if hi - lo < s_len:
        return False
      start = hi - s_len
      for j in range(s_len):
        if buf[start + j] != s_bytes[j]:
          return False
      return True

    hits = _pimap(_check, n)
    if valid is not None:
      return Series(MaskedArray(hits, valid), self.series.name, self.series.index)
    return Series(hits, self.series.name, self.series.index)

  def contains(self, substr: str):
    rag, valid = self._unwrap()
    offs = rag.offsets
    buf = rag.values
    s_bytes = substr.encode("utf-8")
    m = len(s_bytes)
    n = len(offs) - 1

    def _check(i):
      lo = offs[i]
      hi = offs[i + 1]
      if m == 0:
        return True
      if hi - lo < m:
        return False
      limit = hi - m + 1
      for pos in range(lo, limit):
        ok = True
        for j in range(m):
          if buf[pos + j] != s_bytes[j]:
            ok = False
            break
        if ok:
          return True
      return False

    hits = _pimap(_check, n)
    if valid is not None:
      return Series(MaskedArray(hits, valid), self.series.name, self.series.index)
    return Series(hits, self.series.name, self.series.index)

  def lower(self):
    rag, valid = self._unwrap()
    buf = rag.values
    out = np.where((buf >= np.uint8(65)) & (buf <= np.uint8(90)), buf + np.uint8(32), buf)
    res = RaggedArray(out, rag.offsets)
    return Series(MaskedArray(res, valid) if valid is not None else res, self.series.name, self.series.index)

  def upper(self):
    rag, valid = self._unwrap()
    buf = rag.values
    out = np.where((buf >= np.uint8(97)) & (buf <= np.uint8(122)), buf - np.uint8(32), buf)
    res = RaggedArray(out, rag.offsets)
    return Series(MaskedArray(res, valid) if valid is not None else res, self.series.name, self.series.index)


@dataclass(frozen=True)
class Expanding:
  """Expanding cumulative window view over a :class:`Series`."""

  __parakeet_record__ = True

  series: Series
  min_periods: Any = 1

  def sum(self):
    vals = self.series.values
    mp = self.min_periods
    if isinstance(vals, MaskedArray):
      s = np.cumsum(np.where(vals.valid, vals.data.astype(np.float64), 0.0))
      c = np.cumsum(vals.valid.astype(np.int64))
      ok = c >= mp
      return Series(MaskedArray(np.where(ok, s, np.nan), ok), self.series.name, self.series.index)
    if vals.dtype.kind == "f":
      v = ~np.isnan(vals)
      s = np.cumsum(np.where(v, vals.astype(np.float64), 0.0))
      c = np.cumsum(v.astype(np.int64))
      return Series(np.where(c >= mp, s, np.nan), self.series.name, self.series.index)
    res = self.series.cumsum()
    if mp <= 1:
      return res
    idx = np.arange(len(vals), dtype=np.int64)
    return Series(np.where(idx + 1 >= mp, res.values.astype(np.float64), np.nan), self.series.name, self.series.index)

  def mean(self):
    vals = self.series.values
    n = len(vals)
    mp = self.min_periods
    if isinstance(vals, MaskedArray):
      s = np.cumsum(np.where(vals.valid, vals.data.astype(np.float64), 0.0))
      c = np.cumsum(vals.valid.astype(np.int64))
      ok = (c >= mp) & (c > 0)
      return Series(
        MaskedArray(np.where(ok, s / np.maximum(c, 1).astype(np.float64), np.nan), ok),
        self.series.name,
        self.series.index,
      )
    if vals.dtype.kind == "f":
      v = ~np.isnan(vals)
      s = np.cumsum(np.where(v, vals.astype(np.float64), 0.0))
      c = np.cumsum(v.astype(np.int64))
      ok = (c >= mp) & (c > 0)
      return Series(np.where(ok, s / np.maximum(c, 1).astype(np.float64), np.nan), self.series.name, self.series.index)
    s = np.cumsum(vals.astype(np.float64))
    c = np.arange(1, n + 1, dtype=np.float64)
    out = s / c
    if mp <= 1:
      return Series(out, self.series.name, self.series.index)
    return Series(np.where(c >= mp, out, np.nan), self.series.name, self.series.index)

  def min(self):
    vals = self.series.values
    mp = self.min_periods
    if isinstance(vals, MaskedArray):
      c = np.cumsum(vals.valid.astype(np.int64))
      clean = np.where(vals.valid, vals.data.astype(np.float64), np.inf)
      m = _pscan(np.minimum, clean)
      ok = (c >= mp) & (c > 0)
      return Series(MaskedArray(np.where(ok, m, np.nan), ok), self.series.name, self.series.index)
    if vals.dtype.kind == "f":
      v = ~np.isnan(vals)
      c = np.cumsum(v.astype(np.int64))
      clean = np.where(v, vals.astype(np.float64), np.inf)
      m = _pscan(np.minimum, clean)
      ok = (c >= mp) & (c > 0)
      return Series(np.where(ok, m, np.nan), self.series.name, self.series.index)
    res = self.series.cummin()
    if mp <= 1:
      return res
    idx = np.arange(len(vals), dtype=np.int64)
    return Series(np.where(idx + 1 >= mp, res.values.astype(np.float64), np.nan), self.series.name, self.series.index)

  def max(self):
    vals = self.series.values
    mp = self.min_periods
    if isinstance(vals, MaskedArray):
      c = np.cumsum(vals.valid.astype(np.int64))
      clean = np.where(vals.valid, vals.data.astype(np.float64), -np.inf)
      m = _pscan(np.maximum, clean)
      ok = (c >= mp) & (c > 0)
      return Series(MaskedArray(np.where(ok, m, np.nan), ok), self.series.name, self.series.index)
    if vals.dtype.kind == "f":
      v = ~np.isnan(vals)
      c = np.cumsum(v.astype(np.int64))
      clean = np.where(v, vals.astype(np.float64), -np.inf)
      m = _pscan(np.maximum, clean)
      ok = (c >= mp) & (c > 0)
      return Series(np.where(ok, m, np.nan), self.series.name, self.series.index)
    res = self.series.cummax()
    if mp <= 1:
      return res
    idx = np.arange(len(vals), dtype=np.int64)
    return Series(np.where(idx + 1 >= mp, res.values.astype(np.float64), np.nan), self.series.name, self.series.index)


_ROLLING_SCAN_THRESHOLD = 32


def _rolling_vhgw(x, w, combine):
  """O(N) van Herk-Gil-Werman fixed-window reduction for any associative combiner.

  Splits ``x`` into blocks of width ``w`` and computes segmented forward prefix
  and backward suffix scans, combining at most two half-blocks per window with
  zero subtractions (no catastrophic cancellation and exact NaN behavior).
  """
  n = len(x)
  f_rst = _pimap(lambda i: (i % w) == 0, n)
  pref, _ = _pscan(
    lambda a, b: (b[0] if b[1] else combine(a[0], b[0]), a[1] | b[1]),
    (x, f_rst),
  )
  xr = _pimap(lambda j: x[n - 1 - j], n)
  b_rst = _pimap(lambda j: ((n - 1 - j) % w) == (w - 1), n)
  bs, _ = _pscan(
    lambda a, b: (b[0] if b[1] else combine(b[0], a[0]), a[1] | b[1]),
    (xr, b_rst),
  )
  return _pimap(
    lambda i: np.nan if i + 1 < w else (pref[i] if (i % w) == (w - 1) else combine(bs[n - 1 - (i + 1 - w)], pref[i])),
    n,
  )


def _chan_seg_step(a, b):
  na, ma, sa, fa = a
  nb, mb, sb, fb = b
  nab = na + nb
  delta = mb - ma
  mab = ma + delta * (nb / nab)
  sab = sa + sb + delta * delta * (na * nb / nab)
  return (
    nb if fb else nab,
    mb if fb else mab,
    sb if fb else sab,
    fa | fb,
  )


def _rolling_vhgw_var(x, w, ddof):
  """O(N) van Herk-Gil-Werman fixed-window variance via Chan's parallel monoid."""
  n = len(x)
  ones = np.ones(n, dtype=np.float64)
  # ``x - x`` is 0.0 for finite inputs and NaN for NaN inputs so singleton blocks
  # (w == 1, ddof == 0) preserve missing observations as NaN (#486).
  zeros = x - x
  f_rst = _pimap(lambda i: (i % w) == 0, n)
  pn, pm, ps, _ = _pscan(_chan_seg_step, (ones, x, zeros, f_rst))
  xr = _pimap(lambda j: x[n - 1 - j], n)
  b_rst = _pimap(lambda j: ((n - 1 - j) % w) == (w - 1), n)
  bn, bm, bs, _ = _pscan(_chan_seg_step, (ones, xr, zeros, b_rst))

  def _win_var(i):
    if i + 1 < w or w <= ddof:
      return np.nan
    if (i % w) == (w - 1):
      return ps[i] / float(w - ddof)
    j = n - 1 - (i + 1 - w)
    na, ma, sa = bn[j], bm[j], bs[j]
    nb, mb, sb = pn[i], pm[i], ps[i]
    nab = na + nb
    delta = mb - ma
    sab = sa + sb + delta * delta * (na * nb / nab)
    return sab / float(w - ddof)

  return _pimap(_win_var, n)


def _rolling_direct_var(x, w, ddof):
  """Single-pass L1-resident window variance for narrow windows (w <= 32)."""
  n = len(x)

  def _cell(i):
    if i + 1 < w or w <= ddof:
      return np.nan
    sl = x[i + 1 - w : i + 1]
    m = np.sum(sl) / float(w)
    d = sl - m
    return np.sum(d * d) / float(w - ddof)

  return _pimap(_cell, n)


@dataclass(frozen=True)
class Rolling:
  """Fixed-window rolling view over a :class:`Series` lowering to L1 loops (small ``w``) or O(N) scans."""

  __parakeet_record__ = True

  series: Series
  window: Any
  min_periods: Any = None

  def _apply_min_periods(self, x, valid, w, mp, agg_kind: str, ddof: int):
    n = len(x)

    def _one(i):
      lo = i + 1 - w if i + 1 > w else 0
      cnt = 0
      if agg_kind == "sum" or agg_kind == "mean":
        acc = 0.0
        for j in range(lo, i + 1):
          xj = x[j]
          ok = (valid[j] if valid is not None else True) and np.isfinite(xj)
          if ok:
            acc += xj
            cnt += 1
        if cnt < mp:
          return np.nan
        if agg_kind == "sum":
          return acc
        return acc / float(cnt) if cnt > 0 else np.nan
      if agg_kind == "min" or agg_kind == "max":
        best = np.inf if agg_kind == "min" else -np.inf
        for j in range(lo, i + 1):
          xj = x[j]
          ok = (valid[j] if valid is not None else True) and np.isfinite(xj)
          if ok:
            if agg_kind == "min":
              if xj < best:
                best = xj
            else:
              if xj > best:
                best = xj
            cnt += 1
        return best if cnt >= mp and cnt > 0 else np.nan
      mean_v = 0.0
      m2 = 0.0
      for j in range(lo, i + 1):
        xj = x[j]
        ok = (valid[j] if valid is not None else True) and np.isfinite(xj)
        if ok:
          cnt += 1
          delta = xj - mean_v
          mean_v += delta / float(cnt)
          m2 += delta * (xj - mean_v)
      if cnt < mp or cnt <= ddof:
        return np.nan
      vv = m2 / float(cnt - ddof)
      return np.sqrt(vv) if agg_kind == "std" else vv

    return _pimap(_one, n)

  def _apply(self, agg_kind: str, ddof: int = 1):
    w = self.window
    if isinstance(w, (int, np.integer)) and int(w) < 0:
      raise ValueError("window must be an integer 0 or greater")
    vals = self.series.values
    n = len(vals)
    is_masked = isinstance(vals, MaskedArray)
    data = vals.data if is_masked else vals
    if self.min_periods is not None:
      mp = int(self.min_periods)
      if mp < 0:
        raise ValueError("min_periods must be >= 0")
      if isinstance(w, (int, np.integer)) and mp > int(w):
        raise ValueError(f"min_periods {mp} must be <= window {int(w)}")
      x_raw = data.astype(np.float64)
      x = np.where(np.isfinite(x_raw), x_raw, np.nan) if data.dtype.kind == "f" else x_raw
      valid = vals.valid if is_masked else None
      out_d = self._apply_min_periods(x, valid, w, mp, agg_kind, ddof)
      if is_masked:
        out_v = ~np.isnan(out_d)
        return Series(MaskedArray(out_d, out_v), self.series.name, self.series.index)
      return Series(out_d, self.series.name, self.series.index)
    if isinstance(w, (int, np.integer)) and int(w) == 0:
      fill = 0.0 if agg_kind == "sum" else np.nan
      out_d = _pimap(lambda i: fill, n)
      if is_masked:
        out_v = _pimap(lambda i: True if agg_kind == "sum" else False, n)
        return Series(MaskedArray(out_d, out_v), self.series.name, self.series.index)
      return Series(out_d, self.series.name, self.series.index)

    # Pandas rolling treats ±inf identically to missing (NaN) across all window aggs (#485).
    x_raw = data.astype(np.float64)
    x = np.where(np.isfinite(x_raw), x_raw, np.nan) if data.dtype.kind == "f" else x_raw

    # Use a single-pass L1 loop for narrow windows (w <= 32, zero temporary scan buffers)
    # and O(N) van Herk-Gil-Werman segmented scans for wide windows (#470, #487).
    if agg_kind == "sum":
      if w <= _ROLLING_SCAN_THRESHOLD:
        out_d = _pimap(lambda i: np.nan if i + 1 < w else np.sum(x[i + 1 - w : i + 1]), n)
      else:
        out_d = _rolling_vhgw(x, w, lambda a, b: a + b)
    elif agg_kind == "mean":
      if w <= _ROLLING_SCAN_THRESHOLD:
        out_d = _pimap(lambda i: np.nan if i + 1 < w else np.sum(x[i + 1 - w : i + 1]) / float(w), n)
      else:
        raw = _rolling_vhgw(x, w, lambda a, b: a + b)
        out_d = _pimap(lambda i: raw[i] / float(w), n)
    elif agg_kind == "min":
      if w <= _ROLLING_SCAN_THRESHOLD:
        out_d = _pimap(lambda i: np.nan if i + 1 < w else np.min(x[i + 1 - w : i + 1]), n)
      else:
        out_d = _rolling_vhgw(x, w, np.minimum)
    elif agg_kind == "max":
      if w <= _ROLLING_SCAN_THRESHOLD:
        out_d = _pimap(lambda i: np.nan if i + 1 < w else np.max(x[i + 1 - w : i + 1]), n)
      else:
        out_d = _rolling_vhgw(x, w, np.maximum)
    elif agg_kind == "var":
      if w <= _ROLLING_SCAN_THRESHOLD:
        out_d = _rolling_direct_var(x, w, ddof)
      else:
        out_d = _rolling_vhgw_var(x, w, ddof)
    else:
      if w <= _ROLLING_SCAN_THRESHOLD:
        raw_v = _rolling_direct_var(x, w, ddof)
      else:
        raw_v = _rolling_vhgw_var(x, w, ddof)
      out_d = _pimap(lambda i: np.sqrt(raw_v[i]), n)

    if is_masked:
      valid = vals.valid
      inv_cs = np.cumsum((~valid).astype(np.int64))
      out_v = _pimap(lambda i: False if i + 1 < w else (inv_cs[i] - (inv_cs[i - w] if i >= w else 0)) == 0, n)
      out_d = _pimap(lambda i: out_d[i] if out_v[i] else np.nan, n)
      return Series(MaskedArray(out_d, out_v), self.series.name, self.series.index)
    return Series(out_d, self.series.name, self.series.index)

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
  """Exponentially weighted moving view over a :class:`Series` (``adjust=False`` or ``adjust=True``).

  Emits canonical first-order affine recurrences ``s = a_t * s + b_t`` that
  lower to chunkwise parallel affine prefix scans across CPU cores and
  single-pass decoupled look-back ``ChainedScan`` kernels on CUDA GPUs.
  """

  __parakeet_record__ = True

  series: Series
  alpha: Any
  adjust: bool = False
  min_periods: int = 0
  ignore_na: bool = False

  def mean(self):
    vals = self.series.values
    is_masked = isinstance(vals, MaskedArray)
    req = self.min_periods if self.min_periods > 1 else 1
    if self.adjust:
      x = vals.data if is_masked else vals
      n = len(x)
      out = np.empty(n, dtype=np.result_type(x, np.float32))
      if n == 0:
        if is_masked:
          return Series(MaskedArray(out, np.empty(0, dtype=np.bool_)), self.series.name, self.series.index)
        return Series(out, self.series.name, self.series.index)
      valid = vals.valid if is_masked else (~np.isnan(x) if x.dtype.kind == "f" else np.ones(n, dtype=np.bool_))
      a = float(self.alpha)
      decay = 1.0 - a
      cnt = np.cumsum(valid.astype(np.int64))
      if decay == 0.0:
        idx = np.arange(n, dtype=np.int64)
        last_v = _pscan(np.maximum, np.where(valid, idx, np.int64(-1)))
        out = np.where((cnt >= req) & (last_v >= 0), x[np.maximum(last_v, np.int64(0))] * 1.0, np.nan).astype(out.dtype)
      else:
        num = 0.0
        den = 0.0
        for t in range(n):
          v_t = valid[t]
          raw_x = x[t] * 1.0 if v_t else 0.0
          step_d = decay if (v_t or not self.ignore_na) else 1.0
          num = step_d * num + raw_x
          den = step_d * den + (1.0 if v_t else 0.0)
          out[t] = (num / den) if (cnt[t] >= req and den > 0.0) else np.nan
      if is_masked:
        out_valid = cnt >= req
        return Series(MaskedArray(out, out_valid), self.series.name, self.series.index)
      return Series(out, self.series.name, self.series.index)

    if is_masked:
      x = vals.data
      valid = vals.valid
      n = len(x)
      out = np.empty(n, dtype=np.result_type(x, np.float32))
      if n == 0:
        return Series(MaskedArray(out, np.empty(0, dtype=np.bool_)), self.series.name, self.series.index)
      a = float(self.alpha)
      decay = 1.0 - a
      cnt = np.cumsum(valid.astype(np.int64))
      s = 0.0
      for t in range(n):
        v_t = valid[t]
        c_t = cnt[t]
        raw_x = x[t] * 1.0
        is_first = c_t == 1
        a_v = 0.0 if is_first else decay
        a_t = a_v if v_t else 1.0
        b_v = raw_x if is_first else a * raw_x
        b_t = b_v if v_t else 0.0
        s = a_t * s + b_t
        out[t] = s if c_t >= req else np.nan
      out_valid = cnt >= req
      return Series(MaskedArray(out, out_valid), self.series.name, self.series.index)
    x = vals
    n = len(x)
    out = np.empty(n, dtype=np.result_type(x, np.float32))
    if n == 0:
      return Series(out, self.series.name, self.series.index)
    a = float(self.alpha)
    decay = 1.0 - a
    if x.dtype.kind == "f" and np.any(np.isnan(x)):
      valid = ~np.isnan(x)
      cnt = np.cumsum(valid.astype(np.int64))
      idx = np.arange(n, dtype=np.int64)
      last_v = _pscan(np.maximum, np.where(valid, idx, np.int64(-1)))
      s = 0.0
      for t in range(n):
        v_t = valid[t]
        c_t = cnt[t]
        raw_x = x[t] * 1.0 if v_t else 0.0
        is_first = c_t == 1
        if v_t and not is_first:
          if self.ignore_na:
            a_t = decay
            b_t = a * raw_x
          else:
            prev_v = last_v[t - 1] if t > 0 else np.int64(-1)
            gap = float(t - prev_v) if prev_v >= 0 else 1.0
            w_prev = decay**gap
            w_tot = w_prev + a
            a_t = w_prev / w_tot if w_tot > 0.0 else 0.0
            b_t = (a / w_tot) * raw_x if w_tot > 0.0 else raw_x
        elif v_t:
          a_t = 0.0
          b_t = raw_x
        else:
          a_t = 1.0
          b_t = 0.0
        s = a_t * s + b_t
        out[t] = s if c_t >= req else np.nan
      return Series(out, self.series.name, self.series.index)
    s = 0.0
    for t in range(n):
      xt = x[t] * 1.0
      b_t = xt if t == 0 else a * xt
      s = decay * s + b_t
      out[t] = s if (t + 1) >= req else np.nan
    return Series(out, self.series.name, self.series.index)

  def var(self, bias: bool = False):
    """Exponentially weighted moving variance (``adjust=False``; data-parallel affine scan)."""
    vals = self.series.values
    x = vals.data if isinstance(vals, MaskedArray) else vals
    valid = vals.valid if isinstance(vals, MaskedArray) else None
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
      return Series(
        MaskedArray(out, np.empty(0, dtype=np.bool_)) if valid is not None else out,
        self.series.name,
        self.series.index,
      )
    a = float(self.alpha)
    decay = 1.0 - a
    da = decay * a
    d2 = decay * decay
    has_unbiased = a > 0.0 and decay > 0.0
    denom_scale = (2.0 * decay / (2.0 - a)) if has_unbiased else 0.0
    log_d2 = np.log(d2) if has_unbiased else 0.0
    if valid is None:
      mean = np.empty(n, dtype=np.float64)
      m_s = 0.0
      for t in range(n):
        xt = x[t] * 1.0
        b_m = xt if t == 0 else a * xt
        m_s = decay * m_s + b_m
        mean[t] = m_s
      diff_sq = _pimap(lambda t: 0.0 if t == 0 else (x[t] * 1.0 - mean[t - 1]) * (x[t] * 1.0 - mean[t - 1]), n)
      v = 0.0
      for t in range(n):
        v = decay * v + da * diff_sq[t]
        if bias:
          out[t] = v
        else:
          denom = denom_scale * (1.0 - np.exp(float(t) * log_d2)) if (t > 0 and has_unbiased) else 0.0
          out[t] = v / denom if denom > 0.0 else np.nan
      return Series(out, self.series.name, self.series.index)
    cnt = np.cumsum(valid.astype(np.int64))
    mean = np.empty(n, dtype=np.float64)
    m_s = 0.0
    for t in range(n):
      v_t = valid[t]
      c_t = cnt[t]
      raw_x = x[t] * 1.0
      is_first = c_t == 1
      a_m0 = 0.0 if is_first else decay
      a_m = a_m0 if v_t else 1.0
      b_m0 = raw_x if is_first else a * raw_x
      b_m = b_m0 if v_t else 0.0
      m_s = a_m * m_s + b_m
      mean[t] = m_s
    diff_sq = _pimap(
      lambda t: ((x[t] * 1.0 - mean[t - 1]) * (x[t] * 1.0 - mean[t - 1])) if (valid[t] and cnt[t] >= 2) else 0.0,
      n,
    )
    v = 0.0
    for t in range(n):
      v_t = valid[t]
      c_t = cnt[t]
      is_step = v_t & (c_t >= 2)
      is_first = v_t & (c_t == 1)
      a_v0 = 0.0 if is_first else 1.0
      a_v = decay if is_step else a_v0
      b_v = da * diff_sq[t] if is_step else 0.0
      v = a_v * v + b_v
      if bias:
        out[t] = v if c_t >= 1 else np.nan
      else:
        c_pos = (c_t >= 2) & has_unbiased
        denom = denom_scale * (1.0 - np.exp(float(c_t - 1) * log_d2)) if c_pos else 0.0
        out[t] = v / denom if denom > 0.0 else np.nan
    out_valid = (cnt >= 1) if bias else ((cnt >= 2) & has_unbiased)
    return Series(MaskedArray(out, out_valid), self.series.name, self.series.index)

  def std(self, bias: bool = False):
    """Exponentially weighted moving standard deviation (``adjust=False``)."""
    v = self.var(bias=bias)
    if isinstance(v.values, MaskedArray):
      return Series(MaskedArray(np.sqrt(v.values.data), v.values.valid), self.series.name, self.series.index)
    return Series(np.sqrt(v.values), self.series.name, self.series.index)


@dataclass(frozen=True)
class Series:
  """Thin 1D column wrapper over a dense ``ndarray``, :class:`~parakeet.arrow.MaskedArray`,
  or :class:`~parakeet.RaggedArray`."""

  __parakeet_record__ = True
  __array_ufunc__ = None

  values: Any
  name: str = ""
  index: RowLabels | None = None
  na_mode: str = ""

  @classmethod
  def from_array(cls, data, valid=None, *, name: str = "") -> Series:
    if isinstance(data, Series):
      return Series(data.values, name=name or data.name, index=data.index)
    if valid is not None:
      return cls(MaskedArray.from_array(data, valid), name=name)
    if isinstance(data, (MaskedArray, RaggedArray)):
      return cls(data, name=name)
    return cls(np.asarray(data), name=name)

  def __array__(self, dtype=None):
    if isinstance(self.values, MaskedArray):
      data = self.values.data
      if isinstance(data, RaggedArray):
        raise TypeError("cannot coerce string/ragged Series to dense ndarray")
      if data.dtype.kind == "f":
        raw = np.where(self.values.valid, data, np.nan)
      elif data.dtype == np.bool_:
        raw = self.values.valid & data
      else:
        raise TypeError("cannot coerce nullable non-float/bool Series directly to ndarray; call .fillna(...) first")
    else:
      raw = self.values
    return raw if dtype is None else raw.astype(dtype)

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
      aligned = _align_series_to_index(self.index, len(self.values), idx, require_exact=True)
      return self._take(aligned)
    if isinstance(idx, (int, np.integer)):
      if isinstance(self.values, MaskedArray):
        return self.values.data[idx]
      return self.values[idx]
    return self._take(idx)

  def _take(self, rows):
    if isinstance(rows, MaskedArray):
      rows = rows.data & rows.valid
    return Series(self.values[rows], self.name, None if self.index is None else self.index.take(rows))

  def head(self, n=5):
    return self[:n]

  def tail(self, n=5):
    start = _tail_start(len(self.values), n)
    return self[start:]

  def isna(self):
    if isinstance(self.values, EncodedArray):
      return Series(self.values.isna(), self.name, self.index)
    if isinstance(self.values, MaskedArray):
      return Series(self.values.isna(), self.name, self.index)
    if isinstance(self.values, RaggedArray):
      return Series(np.zeros(len(self.values), dtype=np.bool_), self.name, self.index)
    return Series(
      np.isnan(self.values) if self.values.dtype.kind == "f" else np.zeros(len(self.values), dtype=np.bool_),
      self.name,
      self.index,
    )

  def isnull(self):
    return self.isna()

  def notna(self):
    if isinstance(self.values, EncodedArray):
      return Series(np.logical_not(self.values.isna()), self.name, self.index)
    if isinstance(self.values, MaskedArray):
      return Series(self.values.notna(), self.name, self.index)
    if isinstance(self.values, RaggedArray):
      return Series(np.ones(len(self.values), dtype=np.bool_), self.name, self.index)
    return Series(
      np.logical_not(np.isnan(self.values))
      if self.values.dtype.kind == "f"
      else np.ones(len(self.values), dtype=np.bool_),
      self.name,
      self.index,
    )

  def notnull(self):
    return self.notna()

  def fillna(self, value):
    if isinstance(self.values, (EncodedArray, MaskedArray)):
      return Series(self.values.fillna(value), self.name, self.index)
    if self.values.dtype.kind == "f":
      return Series(np.where(np.isnan(self.values), value, self.values), self.name, self.index)
    return self

  def dropna(self):
    if isinstance(self.values, MaskedArray):
      index = None if self.index is None else self.index.take(self.values.valid)
      return Series(self.values.dropna(), self.name, index)
    if self.values.dtype.kind == "f":
      return self._take(np.logical_not(np.isnan(self.values)))
    return self

  def clip(self, lower=None, upper=None):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.clip(self.values.data, lower, upper), self.values.valid), self.name, self.index)
    return Series(np.clip(self.values, lower, upper), self.name, self.index)

  def abs(self):
    return abs(self)

  def round(self, decimals=0):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(np.round(self.values.data, decimals), self.values.valid), self.name, self.index)
    return Series(np.round(self.values, decimals), self.name, self.index)

  def astype(self, dtype):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(self.values.data.astype(dtype), self.values.valid), self.name, self.index)
    return Series(self.values.astype(dtype), self.name, self.index)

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
      if self.values.data.dtype.kind == "f":
        keep = self.values.valid & np.logical_not(np.isnan(self.values.data))
        clean = self.values.data[keep]
        if len(clean) == 0:
          return np.nan
        return np.min(clean)
      return self.values.min()
    if self.values.dtype.kind == "f":
      clean = self.values[np.logical_not(np.isnan(self.values))]
      if len(clean) == 0:
        return np.nan
      return np.min(clean)
    return np.min(self.values)

  def max(self):
    if isinstance(self.values, MaskedArray):
      if self.values.data.dtype.kind == "f":
        keep = self.values.valid & np.logical_not(np.isnan(self.values.data))
        clean = self.values.data[keep]
        if len(clean) == 0:
          return np.nan
        return np.max(clean)
      return self.values.max()
    if self.values.dtype.kind == "f":
      clean = self.values[np.logical_not(np.isnan(self.values))]
      if len(clean) == 0:
        return np.nan
      return np.max(clean)
    return np.max(self.values)

  def any(self):
    if isinstance(self.values, MaskedArray):
      if self.values.data.dtype.kind == "f":
        return np.any(self.values.valid & np.logical_not(np.isnan(self.values.data)) & (self.values.data != 0))
      return np.any(self.values.data[self.values.valid])
    if self.values.dtype.kind == "f":
      return np.any(np.logical_not(np.isnan(self.values)) & (self.values != 0))
    return np.any(self.values)

  def all(self):
    if isinstance(self.values, MaskedArray):
      if self.values.data.dtype.kind == "f":
        return np.all(np.logical_not(self.values.valid) | np.isnan(self.values.data) | (self.values.data != 0))
      return np.all(self.values.data[self.values.valid])
    if self.values.dtype.kind == "f":
      return np.all(np.isnan(self.values) | (self.values != 0))
    return np.all(self.values)

  def _label_at(self, pos):
    if self.index is None or isinstance(self.index, RangeAxis):
      return pos
    if len(self.index.levels) == 1:
      return self.index.levels[0][pos]
    out = ()
    for level in self.index.levels:
      out = (*out, level[pos])
    return out

  def idxmin(self):
    if isinstance(self.values, MaskedArray):
      clean = np.where(self.values.valid, self.values.data.astype(np.float64), np.inf)
      pos = np.argmin(clean)
    elif self.values.dtype.kind == "f":
      pos = np.argmin(np.where(np.isnan(self.values), np.inf, self.values))
    else:
      pos = np.argmin(self.values)
    return self._label_at(pos)

  def idxmax(self):
    if isinstance(self.values, MaskedArray):
      clean = np.where(self.values.valid, self.values.data.astype(np.float64), -np.inf)
      pos = np.argmax(clean)
    elif self.values.dtype.kind == "f":
      pos = np.argmax(np.where(np.isnan(self.values), -np.inf, self.values))
    else:
      pos = np.argmax(self.values)
    return self._label_at(pos)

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
    if isinstance(self.values, RaggedArray):
      order = _argsort_ragged(self.values)
      return order if ascending else order[::-1]
    if isinstance(self.values, MaskedArray):
      # Sort valid elements with full precision (incl. 64-bit int64/timestamps and RaggedArray) and place nulls last.
      valid = self.values.valid
      valid_idx = np.nonzero(valid)[0]
      invalid_idx = np.nonzero(np.logical_not(valid))[0]
      if isinstance(self.values.data, RaggedArray):
        sub_ord = _argsort_ragged(self.values.data[valid_idx])
        if not ascending:
          sub_ord = sub_ord[::-1]
      else:
        sub_vals = self.values.data[valid_idx]
        sub_ord = _stable_argsort(sub_vals, ascending=ascending)
      return np.concatenate((valid_idx[sub_ord], invalid_idx), axis=0)
    return _stable_argsort(self.values, ascending=ascending)

  def sort_values(self, ascending=True):
    order = self.argsort(ascending=ascending)
    return self._take(order)

  def nlargest(self, n=5):
    return self._take(_topk_indices(self, n, largest=True))

  def nsmallest(self, n=5):
    return self._take(_topk_indices(self, n, largest=False))

  def unique(self):
    clean = self.values.dropna() if isinstance(self.values, MaskedArray) else self.values
    return _unique_preserve_order(clean)

  def nunique(self):
    return len(self.unique())

  def value_counts(self):
    clean = self.values.dropna() if isinstance(self.values, MaskedArray) else self.values
    if isinstance(clean, RaggedArray):
      u_rag, codes = _factorize_ragged(clean)
      ones = np.ones(len(codes), dtype=np.int64)
      cnts = scatter_reduce(len(u_rag), codes, ones, op="add")
      order = np.argsort(-cnts)
      return DataFrame(Table({"value": u_rag[order], "count": cnts[order]}))
    vals, cnts = np.unique(clean, return_counts=True)
    order = np.argsort(-cnts)
    return DataFrame(Table({"value": vals[order], "count": cnts[order]}))

  def cumsum(self):
    if isinstance(self.values, MaskedArray):
      if self.values.data.dtype.kind == "f":
        is_na = np.logical_not(self.values.valid) | np.isnan(self.values.data)
        filled = np.where(is_na, 0.0, self.values.data)
        out = np.where(is_na, np.nan, np.cumsum(filled))
        return Series(MaskedArray(out, self.values.valid), self.name, self.index)
      return Series(MaskedArray(np.cumsum(self.values.fillna(0)), self.values.valid), self.name, self.index)
    if self.values.dtype.kind == "f":
      is_na = np.isnan(self.values)
      filled = np.where(is_na, 0.0, self.values)
      return Series(np.where(is_na, np.nan, np.cumsum(filled)), self.name, self.index)
    return Series(np.cumsum(self.values), self.name, self.index)

  def cumprod(self):
    if isinstance(self.values, MaskedArray):
      if self.values.data.dtype.kind == "f":
        is_na = np.logical_not(self.values.valid) | np.isnan(self.values.data)
        filled = np.where(is_na, 1.0, self.values.data)
        out = np.where(is_na, np.nan, np.cumprod(filled))
        return Series(MaskedArray(out, self.values.valid), self.name, self.index)
      return Series(MaskedArray(np.cumprod(self.values.fillna(1)), self.values.valid), self.name, self.index)
    if self.values.dtype.kind == "f":
      is_na = np.isnan(self.values)
      filled = np.where(is_na, 1.0, self.values)
      return Series(np.where(is_na, np.nan, np.cumprod(filled)), self.name, self.index)
    return Series(np.cumprod(self.values), self.name, self.index)

  def cummax(self):
    if isinstance(self.values, MaskedArray):
      fill = _min_sentinel(self.values.data)
      if self.values.data.dtype.kind == "f":
        is_na = np.logical_not(self.values.valid) | np.isnan(self.values.data)
        filled = np.where(is_na, fill, self.values.data)
        out = np.where(is_na, np.nan, _pscan(np.maximum, filled))
        return Series(MaskedArray(out, self.values.valid), self.name, self.index)
      return Series(
        MaskedArray(_pscan(np.maximum, self.values.fillna(fill)), self.values.valid),
        self.name,
        self.index,
      )
    if self.values.dtype.kind == "f":
      is_na = np.isnan(self.values)
      filled = np.where(is_na, -np.inf, self.values)
      return Series(np.where(is_na, np.nan, _pscan(np.maximum, filled)), self.name, self.index)
    return Series(_pscan(np.maximum, self.values), self.name, self.index)

  def cummin(self):
    if isinstance(self.values, MaskedArray):
      fill = _max_sentinel(self.values.data)
      if self.values.data.dtype.kind == "f":
        is_na = np.logical_not(self.values.valid) | np.isnan(self.values.data)
        filled = np.where(is_na, fill, self.values.data)
        out = np.where(is_na, np.nan, _pscan(np.minimum, filled))
        return Series(MaskedArray(out, self.values.valid), self.name, self.index)
      return Series(
        MaskedArray(_pscan(np.minimum, self.values.fillna(fill)), self.values.valid),
        self.name,
        self.index,
      )
    if self.values.dtype.kind == "f":
      is_na = np.isnan(self.values)
      filled = np.where(is_na, np.inf, self.values)
      return Series(np.where(is_na, np.nan, _pscan(np.minimum, filled)), self.name, self.index)
    return Series(_pscan(np.minimum, self.values), self.name, self.index)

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
      return Series(MaskedArray(out_d, out_v), self.name, self.index)
    d = self.values
    if fill_value is not None:
      return Series(_pimap(lambda i: d[i - k] if (0 <= i - k < n) else fill_value, n), self.name, self.index)
    if d.dtype.kind == "f":
      return Series(_pimap(lambda i: d[i - k] if (0 <= i - k < n) else np.nan, n), self.name, self.index)
    fill = _zero_for(d)
    out_d = _pimap(lambda i: d[i - k] if (0 <= i - k < n) else fill, n)
    out_v = _pimap(lambda i: 0 <= i - k < n, n)
    return Series(MaskedArray(out_d, out_v), self.name, self.index)

  def diff(self, periods=1):
    base = self.values.data if isinstance(self.values, MaskedArray) else self.values
    if base.dtype == np.bool_:
      prev = self.shift(periods)
      return Series(self.values != prev.values, self.name, self.index)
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
      return Series(hits & self.values.valid, self.name, self.index)
    return Series(_pmap(lambda x: x in target, self.values), self.name, self.index)

  @property
  def str(self) -> StringAccessor:
    return StringAccessor(self)

  @property
  def dt(self) -> DatetimeAccessor:
    return DatetimeAccessor(self)

  def replace(self, to_replace, value=None):
    """Replace scalar value(s) or a ``{old: new}`` mapping with new value(s).

    Matches ``np.nan`` / ``None`` against both IEEE NaN floats and Arrow
    validity bitmaps, updating the output validity bitmap accordingly.
    """
    is_m = isinstance(self.values, MaskedArray)
    raw = self.values.data if is_m else self.values
    orig_valid = self.values.valid if is_m else None
    is_float = not isinstance(raw, RaggedArray) and raw.dtype.kind == "f"
    if is_m:
      elem_missing = (~orig_valid | np.isnan(raw)) if is_float else ~orig_valid
    elif is_float:
      elem_missing = np.isnan(raw)
    else:
      elem_missing = np.zeros(len(raw), dtype=np.bool_)

    def _apply_one(cur_out, cur_valid, old_k, new_v):
      if old_k is None:
        hit = elem_missing
      else:
        key_is_nan = old_k != old_k
        eq_hit = (orig_valid & (raw == old_k)) if is_m else (raw == old_k)
        hit = np.where(key_is_nan, elem_missing, eq_hit)
      next_out = np.where(hit, new_v, cur_out)
      if is_m:
        new_valid = (new_v is not None) and (new_v == new_v)
        next_valid = np.where(hit, new_valid, cur_valid)
      else:
        next_valid = cur_valid
      return next_out, next_valid

    out = raw
    out_valid = orig_valid
    if isinstance(to_replace, dict):
      for old_k, new_v in to_replace.items():
        out, out_valid = _apply_one(out, out_valid, old_k, new_v)
    else:
      out, out_valid = _apply_one(out, out_valid, to_replace, value)
    return Series(MaskedArray(out, out_valid) if is_m else out, self.name, self.index)

  def interpolate(self):
    """Linearly interpolate missing (null / NaN) entries between surrounding valid observations."""
    n = len(self.values)
    is_m = isinstance(self.values, MaskedArray)
    raw = (self.values.data if is_m else self.values).astype(np.float64)
    if is_m:
      valid = self.values.valid & ~np.isnan(raw)
    else:
      valid = ~np.isnan(raw)
    if n == 0:
      return Series(raw, self.name, self.index)
    idx = np.arange(n, dtype=np.int64)
    prev_idx = _pscan(np.maximum, np.where(valid, idx, np.int64(-1)))
    rev_valid = valid[::-1]
    rev_last = _pscan(np.maximum, np.where(rev_valid, idx, np.int64(-1)))
    rev_back = rev_last[::-1]
    next_idx = np.where(rev_back >= 0, np.int64(n - 1) - rev_back, np.int64(-1))
    safe_prev = np.maximum(prev_idx, np.int64(0))
    safe_next = np.maximum(next_idx, np.int64(0))
    prev_val = raw[safe_prev].astype(np.float64)
    next_val = raw[safe_next].astype(np.float64)
    span = np.where((prev_idx >= 0) & (next_idx > prev_idx), next_idx - prev_idx, np.int64(1))
    interp = prev_val + ((idx - prev_idx).astype(np.float64) / span.astype(np.float64)) * (next_val - prev_val)
    out = np.where(
      valid,
      raw.astype(np.float64),
      np.where(
        (prev_idx >= 0) & (next_idx >= 0),
        interp,
        np.where(prev_idx >= 0, prev_val, np.nan),
      ),
    )
    return Series(out, self.name, self.index)

  def corr(self, other):
    """Pearson correlation coefficient between ``self`` and ``other`` over jointly valid entries."""
    other_s = other if isinstance(other, Series) else Series(other)
    x_raw = (self.values.data if isinstance(self.values, MaskedArray) else self.values).astype(np.float64)
    y_raw = (other_s.values.data if isinstance(other_s.values, MaskedArray) else other_s.values).astype(np.float64)
    xv = (self.values.valid & ~np.isnan(x_raw)) if isinstance(self.values, MaskedArray) else ~np.isnan(x_raw)
    yv = (other_s.values.valid & ~np.isnan(y_raw)) if isinstance(other_s.values, MaskedArray) else ~np.isnan(y_raw)
    m = xv & yv
    mf = m.astype(np.float64)
    cnt = np.sum(mf)
    if cnt < 2.0:
      return np.nan
    x_min = np.min(np.where(m, x_raw, np.inf))
    x_max = np.max(np.where(m, x_raw, -np.inf))
    y_min = np.min(np.where(m, y_raw, np.inf))
    y_max = np.max(np.where(m, y_raw, -np.inf))
    if x_min == x_max or y_min == y_max:
      return np.nan
    mx = np.sum(np.where(m, x_raw, 0.0)) / cnt
    my = np.sum(np.where(m, y_raw, 0.0)) / cnt
    dx = np.where(m, x_raw - mx, 0.0)
    dy = np.where(m, y_raw - my, 0.0)
    num = np.sum(dx * dy)
    den = np.sqrt(np.sum(dx * dx) * np.sum(dy * dy))
    return num / den if den > 0.0 else np.nan

  def reset_index(self, drop: bool = False):
    if drop:
      return self
    col_name = self.name if self.name else "value"
    return DataFrame(Table({"index": np.arange(len(self.values), dtype=np.int64), col_name: self.values}))

  def rolling(self, window, min_periods=None):
    return Rolling(self, window, min_periods=min_periods)

  def expanding(self, min_periods=1):
    return Expanding(self, min_periods)

  def ewm(
    self,
    alpha=None,
    *,
    span=None,
    halflife=None,
    com=None,
    adjust: bool = False,
    min_periods: int = 0,
    ignore_na: bool = False,
  ):
    n_spec = (alpha is not None) + (span is not None) + (halflife is not None) + (com is not None)
    if n_spec > 1:
      raise ValueError("ewm() accepts at most one of alpha, span, halflife, or com")
    if alpha is not None:
      a = alpha
    elif span is not None:
      a = 2.0 / (span + 1.0)
    elif com is not None:
      a = 1.0 / (1.0 + com)
    elif halflife is not None:
      a = 1.0 - np.exp(-np.log(2.0) / halflife)
    else:
      a = 0.5
    return EWM(self, a, adjust=adjust, min_periods=min_periods, ignore_na=ignore_na)

  def between(self, left, right, inclusive: str = "both"):
    if inclusive == "both":
      return (self >= left) & (self <= right)
    if inclusive == "neither":
      return (self > left) & (self < right)
    if inclusive == "left":
      return (self >= left) & (self < right)
    if inclusive == "right":
      return (self > left) & (self <= right)
    raise ValueError(f"inclusive must be 'both', 'neither', 'left', or 'right', got {inclusive!r}")

  def where(self, cond, other=np.nan):
    c = cond.values if isinstance(cond, Series) else cond
    c_mask = (c.data & c.valid) if isinstance(c, MaskedArray) else c
    o = other.values if isinstance(other, Series) else other
    if isinstance(self.values, MaskedArray) or isinstance(o, MaskedArray):
      s_data = self.values.data if isinstance(self.values, MaskedArray) else self.values
      s_valid = self.values.valid if isinstance(self.values, MaskedArray) else np.ones(len(s_data), dtype=np.bool_)
      if isinstance(o, MaskedArray):
        o_data = o.data
        o_valid = o.valid
      elif isinstance(o, (float, np.floating)):
        o_data = o
        o_valid = ~np.isnan(o)
      else:
        o_data = o
        o_valid = True
      return Series(
        MaskedArray(np.where(c_mask, s_data, o_data), np.where(c_mask, s_valid, o_valid)),
        self.name,
        self.index,
      )
    return Series(np.where(c_mask, self.values, o), self.name, self.index)

  def mask(self, cond, other=np.nan):
    c = cond.values if isinstance(cond, Series) else cond
    inv = ~c
    return self.where(inv, other)

  def map(self, fn):
    if isinstance(self.values, MaskedArray):
      return Series(MaskedArray(_pmap(fn, self.values.data), self.values.valid), self.name, self.index)
    return Series(_pmap(fn, self.values), self.name, self.index)

  def apply(self, fn):
    return self.map(fn)

  def ffill(self):
    """Forward-fill nulls (or float ``NaN``s) with the last valid observation."""
    vals = self.values
    if isinstance(vals, MaskedArray):
      x = vals.data
      valid = vals.valid
      n = len(x)
      if n == 0:
        return Series(MaskedArray(np.empty(0, dtype=x.dtype), np.empty(0, dtype=np.bool_)), self.name, self.index)
      idx = np.arange(n, dtype=np.int64)
      last_valid = _pscan(np.maximum, np.where(valid, idx, np.int64(-1)))
      out_v = last_valid >= 0
      out = np.where(out_v, x[np.maximum(last_valid, np.int64(0))], _zero_for(x))
      return Series(MaskedArray(out, out_v), self.name, self.index)
    x = vals
    n = len(x)
    if n == 0:
      return Series(np.empty(0, dtype=x.dtype), self.name, self.index)
    if x.dtype.kind == "f":
      idx = np.arange(n, dtype=np.int64)
      last_valid = _pscan(np.maximum, np.where(~np.isnan(x), idx, np.int64(-1)))
      out = np.where(last_valid >= 0, x[np.maximum(last_valid, np.int64(0))], np.nan)
      return Series(out, self.name, self.index)
    return Series(x.copy(), self.name, self.index)

  def bfill(self):
    """Backward-fill nulls (or float ``NaN``s) with the next valid observation."""
    vals = self.values
    if isinstance(vals, MaskedArray):
      x = vals.data
      valid = vals.valid
      n = len(x)
      if n == 0:
        return Series(MaskedArray(np.empty(0, dtype=x.dtype), np.empty(0, dtype=np.bool_)), self.name, self.index)
      idx = np.arange(n, dtype=np.int64)
      rev_last = _pscan(np.maximum, np.where(valid[::-1], idx, np.int64(-1)))
      rev_back = rev_last[::-1]
      next_valid = np.where(rev_back >= 0, np.int64(n - 1) - rev_back, np.int64(-1))
      out_v = next_valid >= 0
      out = np.where(out_v, x[np.maximum(next_valid, np.int64(0))], _zero_for(x))
      return Series(MaskedArray(out, out_v), self.name, self.index)
    x = vals
    n = len(x)
    if n == 0:
      return Series(np.empty(0, dtype=x.dtype), self.name, self.index)
    if x.dtype.kind == "f":
      idx = np.arange(n, dtype=np.int64)
      rev_last = _pscan(np.maximum, np.where(~np.isnan(x[::-1]), idx, np.int64(-1)))
      rev_back = rev_last[::-1]
      next_valid = np.where(rev_back >= 0, np.int64(n - 1) - rev_back, np.int64(-1))
      out = np.where(next_valid >= 0, x[np.maximum(next_valid, np.int64(0))], np.nan)
      return Series(out, self.name, self.index)
    return Series(x.copy(), self.name, self.index)

  def rank(self, method: str = "average", ascending: bool = True):
    """1-based rank matching ``pandas.Series.rank(method=..., ascending=...)``."""
    is_masked = isinstance(self.values, MaskedArray)
    raw = self.values.data if is_masked else self.values
    is_float = raw.dtype.kind == "f"
    if is_masked:
      valid = self.values.valid & ~np.isnan(raw) if is_float else self.values.valid
    elif is_float:
      valid = ~np.isnan(raw)
    else:
      valid = None
    n = len(raw)
    if is_masked:
      if is_float:
        key = np.where(self.values.valid, raw if ascending else -raw, np.nan)
      else:
        key = np.where(self.values.valid, raw if ascending else -raw, _max_sentinel(raw))
      order = np.argsort(key, kind="mergesort")
    elif ascending:
      order = np.argsort(raw, kind="mergesort")
    else:
      order = np.argsort(-raw, kind="mergesort")
    if n == 0:
      ranks = np.empty(0, dtype=np.float64)
    elif method == "first":
      first_rank = np.arange(1, n + 1, dtype=np.float64)
      if valid is not None:
        first_rank = np.where(valid[order], first_rank, np.nan)
      ranks = _scatter_perm(order, first_rank)
    else:
      sorted_vals = raw[order]
      if is_masked:
        sorted_valid = valid[order]
      elif is_float:
        sorted_valid = ~np.isnan(sorted_vals)
      else:
        sorted_valid = None
      idx = np.arange(n, dtype=np.int64)
      prev = np.maximum(idx - 1, 0)
      if sorted_valid is not None:
        is_start = (idx == 0) | (~sorted_valid) | (~sorted_valid[prev]) | (sorted_vals != sorted_vals[prev])
      else:
        is_start = (idx == 0) | (sorted_vals != sorted_vals[prev])
      if method == "min":
        g_start = _pscan(np.maximum, np.where(is_start, idx, np.int64(0)))
        sorted_rank = (g_start + 1).astype(np.float64)
      elif method == "max":
        nxt = np.minimum(idx + 1, n - 1)
        is_end = (idx == n - 1) | is_start[nxt]
        g_end = _pscan(np.minimum, np.where(is_end[::-1], n - idx, n))[::-1]
        sorted_rank = g_end.astype(np.float64)
      elif method == "average":
        g_start = _pscan(np.maximum, np.where(is_start, idx, np.int64(0)))
        nxt = np.minimum(idx + 1, n - 1)
        is_end = (idx == n - 1) | is_start[nxt]
        g_end = _pscan(np.minimum, np.where(is_end[::-1], n - idx, n))[::-1]
        sorted_rank = 0.5 * (g_start + g_end + 1).astype(np.float64)
      else:
        raise ValueError(f"unsupported rank method {method!r}")
      if sorted_valid is not None:
        sorted_rank = np.where(sorted_valid, sorted_rank, np.nan)
      ranks = _scatter_perm(order, sorted_rank)
    if is_masked:
      return Series(MaskedArray(ranks, valid), self.name, self.index)
    return Series(ranks, self.name, self.index)

  def _arithmetic_inputs(self, other):
    if not isinstance(other, Series):
      return self.values, other, self.index, self.name, self.na_mode
    name = self.name if self.name == other.name else ""
    shared_na = "float" if (self.na_mode == "float" or other.na_mode == "float") else ""
    if self.index is other.index or (
      isinstance(self.index, RangeAxis)
      and isinstance(other.index, RangeAxis)
      and matching_extent(self.index.size, other.index.size)
    ):
      return self.values, other.values, self.index, name, shared_na
    if (
      isinstance(self.index, RowLabels)
      and isinstance(other.index, RowLabels)
      and shared_labels(self.index, other.index)
    ):
      return self.values, other.values, self.index, name, shared_na
    dense_both = (not isinstance(self.values, MaskedArray) or self.na_mode == "float") and (
      not isinstance(other.values, MaskedArray) or other.na_mode == "float"
    )
    aligned_na = "float" if dense_both else ""
    if (self.index is None or isinstance(self.index, RangeAxis)) and (
      other.index is None or isinstance(other.index, RangeAxis)
    ):
      nl, nr = len(self.values), len(other.values)
      size = max(nl, nr)
      positions = np.arange(size, dtype=np.int64)
      return (
        gather_numeric(self.values, np.minimum(positions, nl)),
        gather_numeric(other.values, np.minimum(positions, nr)),
        RangeAxis(size),
        name,
        aligned_na,
      )
    index, left, right = align_rows(self.index, other.index, len(self.values), len(other.values))
    return gather_numeric(self.values, left), gather_numeric(other.values, right), index, name, aligned_na

  def __pow__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    if isinstance(lhs, MaskedArray) and isinstance(rhs, MaskedArray):
      identity = (lhs.valid & (lhs.data == 1)) | (rhs.valid & (rhs.data == 0))
      values = np.where(identity, 1, lhs.data**rhs.data)
      return Series(MaskedArray(values, (lhs.valid & rhs.valid) | identity), name, labels, na_mode)
    return Series(lhs**rhs, name, labels, na_mode)

  def __rpow__(self, other):
    return Series(other**self.values, self.name, self.index, self.na_mode)

  def __floordiv__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs // rhs, name, labels, na_mode)

  def __rfloordiv__(self, other):
    return Series(other // self.values, self.name, self.index, self.na_mode)

  def __mod__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs % rhs, name, labels, na_mode)

  def __rmod__(self, other):
    return Series(other % self.values, self.name, self.index, self.na_mode)

  def __neg__(self):
    return Series(-self.values, self.name, self.index, self.na_mode)

  def __pos__(self):
    return Series(+self.values, self.name, self.index, self.na_mode)

  def __abs__(self):
    return Series(abs(self.values), self.name, self.index, self.na_mode)

  def __invert__(self):
    return Series(~self.values, self.name, self.index, self.na_mode)

  def __add__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs + rhs, name, labels, na_mode)

  def __radd__(self, other):
    return Series(other + self.values, self.name, self.index, self.na_mode)

  def __sub__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs - rhs, name, labels, na_mode)

  def __rsub__(self, other):
    return Series(other - self.values, self.name, self.index, self.na_mode)

  def __mul__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs * rhs, name, labels, na_mode)

  def __rmul__(self, other):
    return Series(other * self.values, self.name, self.index, self.na_mode)

  def __truediv__(self, other):
    lhs, rhs, labels, name, na_mode = self._arithmetic_inputs(other)
    return Series(lhs / rhs, name, labels, na_mode)

  def __rtruediv__(self, other):
    return Series(other / self.values, self.name, self.index, self.na_mode)

  def __and__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values & rhs, self.name, self.index)

  def __rand__(self, other):
    return Series(other & self.values, self.name, self.index)

  def __or__(self, other):
    rhs = other.values if isinstance(other, Series) else other
    return Series(self.values | rhs, self.name, self.index)

  def __ror__(self, other):
    return Series(other | self.values, self.name, self.index)

  def _comparison_rhs(self, other):
    if isinstance(other, Series):
      if not same_rows(self.index, other.index, len(self.values), len(other.values)):
        raise ValueError("can only compare identically labeled Series")
      return other.values
    return other

  def __lt__(self, other):
    rhs = self._comparison_rhs(other)
    return Series(self.values < rhs, self.name, self.index)

  def __le__(self, other):
    rhs = self._comparison_rhs(other)
    return Series(self.values <= rhs, self.name, self.index)

  def __gt__(self, other):
    rhs = self._comparison_rhs(other)
    return Series(self.values > rhs, self.name, self.index)

  def __ge__(self, other):
    rhs = self._comparison_rhs(other)
    return Series(self.values >= rhs, self.name, self.index)

  def __eq__(self, other):
    rhs = self._comparison_rhs(other)
    if isinstance(self.values, RaggedArray) and isinstance(rhs, (str, bytes)):
      return Series(_ragged_matches(self.values, rhs), self.name, self.index)
    if (
      isinstance(self.values, MaskedArray)
      and isinstance(self.values.data, RaggedArray)
      and isinstance(rhs, (str, bytes))
    ):
      return Series(MaskedArray(_ragged_matches(self.values.data, rhs), self.values.valid), self.name, self.index)
    return Series(self.values == rhs, self.name, self.index)

  def __ne__(self, other):
    rhs = self._comparison_rhs(other)
    if isinstance(self.values, RaggedArray) and isinstance(rhs, (str, bytes)):
      return Series(~_ragged_matches(self.values, rhs), self.name, self.index)
    if (
      isinstance(self.values, MaskedArray)
      and isinstance(self.values.data, RaggedArray)
      and isinstance(rhs, (str, bytes))
    ):
      return Series(MaskedArray(~_ragged_matches(self.values.data, rhs), self.values.valid), self.name, self.index)
    return Series(self.values != rhs, self.name, self.index)

  def __arrow_c_array__(self, requested_schema=None):
    return _arrow.to_arrow(self.values, requested_schema=requested_schema)


def _norm_agg_op(op) -> str:
  if isinstance(op, str):
    return op
  if op is len:
    return "size"
  if op is min:
    return "min"
  if op is max:
    return "max"
  if op is sum:
    return "sum"
  raise ValueError(f"unsupported groupby aggregation {op!r}")


def _agg_col_name(op) -> str:
  if op is len:
    return "len"
  return _norm_agg_op(op)


@dataclass(frozen=True)
class SeriesGroupBy:
  """Single-column grouped view returned by ``df.groupby(key)[col]``."""

  __parakeet_record__ = True

  groupby: GroupBy
  col_name: str

  def _wrap_result(self, vals):
    if not self.groupby.as_index and self.groupby.group_keys is not None:
      cols: dict[str, Any] = {}
      if isinstance(self.groupby.key_name, tuple):
        for kn, kv in zip(self.groupby.key_name, self.groupby.group_keys):
          cols = {**cols, kn: kv}
      elif self.groupby.key_name:
        cols = {self.groupby.key_name: self.groupby.group_keys}
      cols = {**cols, self.col_name: vals}
      return DataFrame(Table(cols))
    return Series(vals, self.col_name)

  def sum(self):
    return self._wrap_result(self.groupby.sum(self.col_name))

  def prod(self):
    return self._wrap_result(self.groupby.prod(self.col_name))

  def min(self):
    return self._wrap_result(self.groupby.min(self.col_name))

  def max(self):
    return self._wrap_result(self.groupby.max(self.col_name))

  def count(self):
    return self._wrap_result(self.groupby.count(self.col_name))

  def size(self):
    return self._wrap_result(self.groupby._size_raw())

  def mean(self):
    return self._wrap_result(self.groupby.mean(self.col_name))

  def var(self, ddof=1):
    return self._wrap_result(self.groupby.var(self.col_name, ddof=ddof))

  def std(self, ddof=1):
    return self._wrap_result(self.groupby.std(self.col_name, ddof=ddof))

  def first(self):
    return self._wrap_result(self.groupby.first(self.col_name))

  def last(self):
    return self._wrap_result(self.groupby.last(self.col_name))

  def nunique(self):
    return self._wrap_result(self.groupby.nunique(self.col_name))

  def transform(self, op: str = "mean"):
    return self.groupby.transform(self.col_name, op=op)

  def agg(self, ops):
    """Apply a string, callable (``len``/``min``/``max``/``sum``), list/tuple, or dict of aggregations."""
    if isinstance(ops, str) or callable(ops):
      return self._wrap_result(self.groupby._dispatch_agg(self.col_name, _norm_agg_op(ops)))
    cols: dict[str, Any] = {}
    if self.groupby.group_keys is not None:
      if isinstance(self.groupby.key_name, tuple):
        for kn, kv in zip(self.groupby.key_name, self.groupby.group_keys):
          cols = {**cols, kn: kv}
      elif self.groupby.key_name:
        cols = {self.groupby.key_name: self.groupby.group_keys}
    memo: dict[tuple[str, str], Any] = {}
    if isinstance(ops, dict):
      for out_k, op_spec in ops.items():
        val, memo = self.groupby._dispatch_agg_memo(self.col_name, _norm_agg_op(op_spec), memo)
        cols = {**cols, out_k: val}
    else:
      for op_spec in ops:
        col_name = _agg_col_name(op_spec)
        op_name = _norm_agg_op(op_spec)
        val, memo = self.groupby._dispatch_agg_memo(self.col_name, op_name, memo)
        cols = {**cols, col_name: val}
    return DataFrame(Table(cols))


@dataclass(frozen=True)
class GroupBy:
  """Grouped view of a :class:`DataFrame` lowering aggregations directly to ``IndexScatter``."""

  __parakeet_record__ = True

  frame: DataFrame
  keys: Any
  n_groups: Any
  key_valid: Any = None
  key_name: Any = ""
  group_keys: Any = None
  as_index: bool = True

  def __getitem__(self, col_name):
    if isinstance(col_name, (list, tuple)):
      sub_cols = {k: self.frame.table.columns[k] for k in col_name}
      return GroupBy(
        DataFrame(Table(sub_cols)),
        self.keys,
        self.n_groups,
        self.key_valid,
        self.key_name,
        self.group_keys,
        self.as_index,
      )
    return SeriesGroupBy(self, col_name)

  def __getattr__(self, name: str):
    if name in self.frame.table.columns:
      return SeriesGroupBy(self, name)
    raise AttributeError(f"GroupBy has no column or attribute {name!r}")

  def _key_cols_dict(self) -> dict[str, Any]:
    cols: dict[str, Any] = {}
    if self.group_keys is not None:
      if isinstance(self.key_name, tuple):
        for kn, kv in zip(self.key_name, self.group_keys):
          cols = {**cols, kn: kv}
      elif self.key_name:
        cols = {self.key_name: self.group_keys}
    return cols

  def _non_key_columns(self, numeric_only: bool = True) -> tuple[str, ...]:
    key_set = self.key_name if isinstance(self.key_name, tuple) else ((self.key_name,) if self.key_name else ())
    out = ()
    for c in self.frame.table.column_names:
      if c not in key_set:
        col = self.frame.table.columns[c]
        raw = col.data if isinstance(col, MaskedArray) else col
        if not (numeric_only and isinstance(raw, RaggedArray)):
          out = (*out, c)
    return out

  def _agg_all(self, op: str, numeric_only: bool = True):
    cols = self._key_cols_dict()
    for c in self._non_key_columns(numeric_only=numeric_only):
      cols = {**cols, c: self._dispatch_agg(c, op)}
    return DataFrame(Table(cols))

  def _col_valid_mask(self, col):
    if isinstance(col, MaskedArray):
      raw = col.data
      m = col.valid
      if not isinstance(raw, RaggedArray) and raw.dtype.kind == "f":
        m = m & ~np.isnan(raw)
      return m if self.key_valid is None else (m & self.key_valid)
    if not isinstance(col, RaggedArray) and col.dtype.kind == "f":
      m = ~np.isnan(col)
      return m if self.key_valid is None else (m & self.key_valid)
    return self.key_valid

  def _agg_col(self, col, op: str):
    raw = col.data if isinstance(col, MaskedArray) else col
    mask = self._col_valid_mask(col)
    return scatter_reduce(self.n_groups, self.keys, raw, op=op, where=mask)

  def _count_col(self, col):
    ones = np.ones(len(self.keys), dtype=np.int64)
    mask = self._col_valid_mask(col)
    return scatter_reduce(self.n_groups, self.keys, ones, op="add", where=mask)

  def _mean_col(self, col):
    s = self._agg_col(col, "add")
    c = self._count_col(col)
    return s.astype(np.float64) / c.astype(np.float64)

  def _var_col(self, col, ddof=1):
    raw = col.data if isinstance(col, MaskedArray) else col
    x = raw if raw.dtype == np.float64 else raw.astype(np.float64)
    mask = self._col_valid_mask(col)
    ones = np.ones(len(self.keys), dtype=np.int64)
    s1 = scatter_reduce(self.n_groups, self.keys, x, op="add", where=mask)
    c = scatter_reduce(self.n_groups, self.keys, ones, op="add", where=mask).astype(np.float64)
    if self.n_groups == 0:
      return np.empty(0, dtype=np.float64)
    mean = np.where(c > 0.0, s1 / c, 0.0)
    safe_keys = np.where(self.key_valid, self.keys, 0) if self.key_valid is not None else self.keys
    sq_diff = scatter_reduce(self.n_groups, self.keys, (x - mean[safe_keys]) ** 2, op="add", where=mask)
    denom = c - ddof
    return np.where(denom > 0.0, sq_diff / denom, np.nan)

  def _gather_group_idx(self, col, grp_idx, has_val):
    raw = col.data if isinstance(col, MaskedArray) else col
    n = len(self.keys)
    m = self.n_groups
    if n == 0:
      if isinstance(raw, RaggedArray):
        empty_rag = RaggedArray(np.empty(0, dtype=raw.values.dtype), np.zeros(m + 1, dtype=np.int64))
        return MaskedArray(empty_rag, np.zeros(m, dtype=np.bool_))
      if not isinstance(col, MaskedArray) and raw.dtype.kind == "f":
        return np.full(m, np.nan, dtype=raw.dtype)
      return MaskedArray(np.zeros(m, dtype=raw.dtype), np.zeros(m, dtype=np.bool_))
    safe_idx = np.where(has_val, grp_idx, 0)
    gathered = raw[safe_idx]
    if isinstance(col, MaskedArray):
      return MaskedArray(gathered, has_val)
    if not isinstance(raw, RaggedArray) and raw.dtype.kind == "f":
      return np.where(has_val, gathered, np.nan)
    return MaskedArray(gathered, has_val)

  def _first_col(self, col):
    n = len(self.keys)
    idx = np.arange(n, dtype=np.int64)
    mask = self._col_valid_mask(col)
    first_idx = scatter_reduce(self.n_groups, self.keys, idx, op="min", where=mask)
    has_val = first_idx < n
    return self._gather_group_idx(col, first_idx, has_val)

  def _last_col(self, col):
    n = len(self.keys)
    idx = np.arange(n, dtype=np.int64)
    mask = self._col_valid_mask(col)
    last_idx = scatter_reduce(self.n_groups, self.keys, idx, op="max", where=mask)
    has_val = last_idx >= 0
    return self._gather_group_idx(col, last_idx, has_val)

  def _nunique_col(self, col):
    u_vals, v_codes, v_valid = _factorize_column(col)
    if v_valid is not None and self.key_valid is not None:
      mask = v_valid & self.key_valid
    elif v_valid is not None:
      mask = v_valid
    else:
      mask = self.key_valid
    stride = np.int64(max(len(u_vals), 1))
    pair_key = self.keys.astype(np.int64) * stride + v_codes.astype(np.int64)
    if mask is not None:
      u_pairs = np.unique(pair_key[mask])
    else:
      u_pairs = np.unique(pair_key)
    grp_of_pair = u_pairs // stride
    ones = np.ones(len(grp_of_pair), dtype=np.int64)
    return scatter_reduce(self.n_groups, grp_of_pair, ones, op="add")

  def _size_raw(self):
    ones = np.ones(len(self.keys), dtype=np.int64)
    return scatter_reduce(self.n_groups, self.keys, ones, op="add", where=self.key_valid)

  def size(self):
    cnts = self._size_raw()
    if not self.as_index and self.group_keys is not None:
      cols = self._key_cols_dict()
      cols = {**cols, "size": cnts}
      return DataFrame(Table(cols))
    return Series(cnts, "size")

  def sum(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("sum", numeric_only=True)
    return self._agg_col(self.frame.table.columns[col_name], "add")

  def prod(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("prod", numeric_only=True)
    return self._agg_col(self.frame.table.columns[col_name], "mul")

  def min(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("min", numeric_only=True)
    return self._agg_col(self.frame.table.columns[col_name], "min")

  def max(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("max", numeric_only=True)
    return self._agg_col(self.frame.table.columns[col_name], "max")

  def count(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("count", numeric_only=False)
    return self._count_col(self.frame.table.columns[col_name])

  def mean(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("mean", numeric_only=True)
    return self._mean_col(self.frame.table.columns[col_name])

  def var(self, col_name: str | None = None, ddof=1):
    if col_name is None:
      cols = self._key_cols_dict()
      for c in self._non_key_columns(numeric_only=True):
        cols = {**cols, c: self._var_col(self.frame.table.columns[c], ddof=ddof)}
      return DataFrame(Table(cols))
    return self._var_col(self.frame.table.columns[col_name], ddof=ddof)

  def std(self, col_name: str | None = None, ddof=1):
    if col_name is None:
      cols = self._key_cols_dict()
      for c in self._non_key_columns(numeric_only=True):
        cols = {**cols, c: np.sqrt(self._var_col(self.frame.table.columns[c], ddof=ddof))}
      return DataFrame(Table(cols))
    return np.sqrt(self._var_col(self.frame.table.columns[col_name], ddof=ddof))

  def first(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("first", numeric_only=False)
    return self._first_col(self.frame.table.columns[col_name])

  def last(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("last", numeric_only=False)
    return self._last_col(self.frame.table.columns[col_name])

  def nunique(self, col_name: str | None = None):
    if col_name is None:
      return self._agg_all("nunique", numeric_only=False)
    return self._nunique_col(self.frame.table.columns[col_name])

  def apply(self, fn):
    """Apply a pure function ``fn(group_df)`` returning a scalar to each group."""
    m = self.n_groups
    out = np.empty(m, dtype=np.float64)
    for g in range(m):
      mask = self.keys == g
      if self.key_valid is not None:
        mask = mask & self.key_valid
      sub = self.frame[mask]
      out[g] = fn(sub)
    if not self.as_index and self.group_keys is not None:
      cols = self._key_cols_dict()
      cols = {**cols, "value": out}
      return DataFrame(Table(cols))
    return Series(out, "")

  def _sum_col_memo(self, col_name: str, col, memo: dict[str, Any], as_float64: bool = False):
    raw = col.data if isinstance(col, MaskedArray) else col
    is_f64 = raw.dtype == np.float64
    if as_float64 or is_f64:
      key = col_name + "\x00sum\x00float64"
      if key in memo:
        return memo[key], memo
      mask = self._col_valid_mask(col)
      vals = raw if is_f64 else raw.astype(np.float64)
      res = scatter_reduce(self.n_groups, self.keys, vals, op="add", where=mask)
      return res, {**memo, key: res}
    key = col_name + "\x00sum\x00raw"
    if key in memo:
      return memo[key], memo
    res = self._agg_col(col, "add")
    return res, {**memo, key: res}

  def _count_col_memo(self, col_name: str, col, memo: dict[str, Any]):
    key = col_name + "\x00count"
    if key in memo:
      return memo[key], memo
    res = self._count_col(col)
    return res, {**memo, key: res}

  def _mean_col_memo(self, col_name: str, col, memo: dict[str, Any]):
    s, memo = self._sum_col_memo(col_name, col, memo, as_float64=True)
    c, memo = self._count_col_memo(col_name, col, memo)
    return s / c.astype(np.float64), memo

  def _var_col_memo(self, col_name: str, col, ddof=1, memo: dict[str, Any] | None = None):
    if memo is None:
      memo = {}
    raw = col.data if isinstance(col, MaskedArray) else col
    x = raw if raw.dtype == np.float64 else raw.astype(np.float64)
    mask = self._col_valid_mask(col)
    s1, memo = self._sum_col_memo(col_name, col, memo, as_float64=True)
    c_raw, memo = self._count_col_memo(col_name, col, memo)
    c = c_raw.astype(np.float64)
    if self.n_groups == 0:
      return np.empty(0, dtype=np.float64), memo
    mean = np.where(c > 0.0, s1 / c, 0.0)
    safe_keys = np.where(self.key_valid, self.keys, 0) if self.key_valid is not None else self.keys
    sq_diff = scatter_reduce(self.n_groups, self.keys, (x - mean[safe_keys]) ** 2, op="add", where=mask)
    denom = c - ddof
    return np.where(denom > 0.0, sq_diff / denom, np.nan), memo

  def _dispatch_agg_memo(self, col_name: str, op: str, memo: dict[str, Any]):
    op_s = _norm_agg_op(op)
    col = self.frame.table.columns[col_name]
    if op_s == "sum":
      return self._sum_col_memo(col_name, col, memo)
    if op_s == "mean":
      return self._mean_col_memo(col_name, col, memo)
    if op_s == "count":
      return self._count_col_memo(col_name, col, memo)
    if op_s == "var":
      return self._var_col_memo(col_name, col, 1, memo)
    if op_s == "std":
      v, memo = self._var_col_memo(col_name, col, 1, memo)
      return np.sqrt(v), memo
    return self._dispatch_agg(col_name, op_s), memo

  def _dispatch_agg(self, col_name: str, op: str):
    op_s = _norm_agg_op(op)
    col = self.frame.table.columns[col_name]
    if op_s == "sum":
      return self._agg_col(col, "add")
    if op_s == "mean":
      return self._mean_col(col)
    if op_s == "min":
      return self._agg_col(col, "min")
    if op_s == "max":
      return self._agg_col(col, "max")
    if op_s == "prod":
      return self._agg_col(col, "mul")
    if op_s == "count":
      return self._count_col(col)
    if op_s == "size":
      return self._size_raw()
    if op_s == "var":
      return self._var_col(col)
    if op_s == "std":
      return np.sqrt(self._var_col(col))
    if op_s == "first":
      return self._first_col(col)
    if op_s == "last":
      return self._last_col(col)
    if op_s == "nunique":
      return self._nunique_col(col)
    raise ValueError(f"unsupported groupby aggregation {op!r}")

  def agg(self, spec: dict[str, Any]):
    """Run multiple aggregations into one :class:`DataFrame` (sibling scatters fuse).

    ``spec`` maps ``col_name -> op_name`` (e.g. ``{"salary": "mean"}``),
    ``col_name -> [op1, op2, ...]`` (producing ``f"{col_name}_{op}"`` columns),
    or ``out_name -> (col_name, op_name)`` (e.g. ``{"avg_sal": ("salary", "mean")}``).
    """
    cols = self._key_cols_dict()
    memo: dict[tuple[str, str], Any] = {}
    for out_k, target in spec.items():
      if isinstance(target, list):
        for op_spec in target:
          col_label = _agg_col_name(op_spec)
          op_name = _norm_agg_op(op_spec)
          val, memo = self._dispatch_agg_memo(out_k, op_name, memo)
          cols = {**cols, out_k + "_" + col_label: val}
      elif isinstance(target, tuple):
        col_name, op_spec = target
        val, memo = self._dispatch_agg_memo(col_name, op_spec, memo)
        cols = {**cols, out_k: val}
      else:
        val, memo = self._dispatch_agg_memo(out_k, target, memo)
        cols = {**cols, out_k: val}
    return DataFrame(Table(cols))

  def transform(self, col_name: str, op: str = "mean"):
    """Broadcast a group aggregation back to the original row index."""
    agg_vals = self._dispatch_agg(col_name, op)
    n_rows = len(self.keys)
    n_grp = len(agg_vals)
    is_masked_agg = isinstance(agg_vals, MaskedArray)
    base = agg_vals.data if is_masked_agg else agg_vals
    if n_grp == 0:
      if isinstance(base, RaggedArray):
        empty_rag = RaggedArray(np.empty(0, dtype=base.values.dtype), np.zeros(n_rows + 1, dtype=np.int64))
        return Series(MaskedArray(empty_rag, np.zeros(n_rows, dtype=np.bool_)), col_name)
      zeros = np.zeros(n_rows, dtype=base.dtype)
      if self.key_valid is not None or is_masked_agg:
        return Series(MaskedArray(zeros, np.zeros(n_rows, dtype=np.bool_)), col_name)
      return Series(zeros, col_name)
    if self.key_valid is not None:
      safe_keys = np.where(self.key_valid, self.keys, 0)
      if is_masked_agg:
        return Series(MaskedArray(base[safe_keys], agg_vals.valid[safe_keys] & self.key_valid), col_name)
      return Series(MaskedArray(base[safe_keys], self.key_valid), col_name)
    return Series(agg_vals[self.keys], col_name)


@dataclass(frozen=True)
class _ILoc:
  """Positional row indexer (``df.iloc[start:stop]`` or ``df.iloc[indices]``)."""

  __parakeet_record__ = True

  frame: DataFrame

  def __getitem__(self, idx):
    return DataFrame(self.frame.table.take(idx))


@dataclass(frozen=True)
class _Loc:
  """Boolean-mask and column selector (``df.loc[mask]`` or ``df.loc[mask, col_or_cols]``)."""

  __parakeet_record__ = True

  frame: DataFrame

  def __getitem__(self, key):
    if isinstance(key, tuple):
      row_sel, col_sel = key
      sub = self.frame[row_sel]
      return sub[col_sel]
    return self.frame[key]


class DataFrame:
  """Thin columnar DataFrame record wrapping :class:`~parakeet.arrow.Table`."""

  __parakeet_record__ = True

  def __init__(self, table, index=None):
    self.index = index
    if isinstance(table, dict):
      norm = {
        k: (
          v.values
          if isinstance(v, Series)
          else (v if isinstance(v, (MaskedArray, RaggedArray, EncodedArray)) else np.asarray(v))
        )
        for k, v in table.items()
      }
      self.table = Table(norm)
    else:
      self.table = table

  def __repr__(self) -> str:
    return f"DataFrame({self.table!r})"

  @classmethod
  def from_dict(cls, columns: dict[str, Any]) -> DataFrame:
    norm = {
      k: (
        v.values
        if isinstance(v, Series)
        else (v if isinstance(v, (MaskedArray, RaggedArray, EncodedArray)) else np.asarray(v))
      )
      for k, v in columns.items()
    }
    return cls(Table(norm))

  @property
  def columns(self) -> tuple[str, ...]:
    return self.table.column_names

  @property
  def shape(self):
    return (len(self.table), len(self.table.column_names))

  @property
  def iloc(self) -> _ILoc:
    return _ILoc(self)

  @property
  def loc(self) -> _Loc:
    return _Loc(self)

  def copy(self) -> DataFrame:
    return DataFrame(self.table, self.index)

  def __len__(self):
    return len(self.table)

  def __contains__(self, name):
    return name in self.table

  def __iter__(self):
    return iter(self.table)

  def __getitem__(self, key):
    if isinstance(key, str):
      return Series(self.table.columns[key], key, self.index)
    if isinstance(key, (list, tuple)):
      return DataFrame(self.table.select(*key), self.index)
    if isinstance(key, Series):
      return self.filter(key)
    return self.filter(key)

  def __getattr__(self, name: str):
    if name in self.table.columns:
      return Series(self.table.columns[name], name, self.index)
    raise AttributeError(f"DataFrame has no column or attribute {name!r}")

  def _pk_setitem(self, key: str, value):
    col = (
      _align_series_to_index(self.index, len(self.table), value, require_exact=False)
      if isinstance(value, Series)
      else value
    )
    return DataFrame(self.table.with_column(key, col), self.index)

  def _take(self, rows):
    return DataFrame(self.table.take(rows), None if self.index is None else self.index.take(rows))

  def head(self, n=5):
    return self._take(slice(0, n))

  def tail(self, n=5):
    start = _tail_start(len(self.table), n)
    return self._take(slice(start, None))

  def filter(self, mask):
    if isinstance(mask, Series):
      m = _align_series_to_index(self.index, len(self.table), mask, require_exact=True)
    else:
      m = mask
    if isinstance(m, MaskedArray):
      m = m.data & m.valid
    return DataFrame(self.table.filter(m), None if self.index is None else self.index.take(m))

  def select(self, *names: str):
    return DataFrame(self.table.select(*names), self.index)

  def drop(self, columns):
    if isinstance(columns, str):
      return DataFrame(self.table.drop(columns), self.index)
    return DataFrame(self.table.drop(*columns), self.index)

  def rename(self, columns: dict[str, str]):
    return DataFrame(self.table.rename(columns), self.index)

  def assign(self, **cols):
    cur = self.table
    n_rows = len(cur)
    for k, v in cols.items():
      if callable(v):
        val = v(DataFrame(cur, self.index))
      else:
        val = v
      col = _align_series_to_index(self.index, n_rows, val, require_exact=False) if isinstance(val, Series) else val
      cur = cur.with_column(k, col)
    return DataFrame(cur, self.index)

  def pipe(self, fn, *args, **kwargs):
    return fn(self, *args, **kwargs)

  def reset_index(self, drop: bool = False):
    if drop:
      return self
    return self

  def apply(self, fn, axis=0):
    """Apply ``fn`` column-wise (``axis=0`` / ``'index'``) or row-wise (``axis=1`` / ``'columns'``)."""
    if axis == 0 or axis == "index":
      col_names = self.table.column_names
      if len(col_names) == 0:
        return Series(np.empty(0, dtype=np.float64), "")
      res_vals = [fn(self[c]) for c in col_names]
      first = res_vals[0]
      if isinstance(first, Series):
        return DataFrame(Table({c: r.values for c, r in zip(col_names, res_vals)}))
      if isinstance(first, (MaskedArray, RaggedArray)):
        return DataFrame(Table({c: r for c, r in zip(col_names, res_vals)}))
      if hasattr(first, "ndim") and first.ndim >= 1:
        return DataFrame(Table({c: r for c, r in zip(col_names, res_vals)}))
      return Series(np.array(res_vals), "")
    if axis == 1 or axis == "columns":
      n = len(self.table)
      col_names = self.table.column_names
      col_dict = self.table.columns

      def _row_fn(i):
        row = {}
        for c in col_names:
          col = col_dict[c]
          base = col.data if isinstance(col, MaskedArray) else col
          if not isinstance(base, RaggedArray):
            if isinstance(col, MaskedArray):
              if base.dtype.kind == "f":
                val = col.data[i] if col.valid[i] else np.nan
              else:
                safe_v = col.data[i] if col.valid[i] else (False if base.dtype == np.bool_ else 0)
                val = MaskedScalar(safe_v, col.valid[i])
            else:
              val = base[i]
            row = {**row, c: val}
        res = fn(row)
        if isinstance(res, MaskedScalar):
          return res.value, res.valid
        return res

      out = _pimap(_row_fn, (n,))
      if isinstance(out, tuple):
        return Series(MaskedArray(out[0], out[1]), "")
      return Series(out, "")
    raise ValueError(f"apply() axis must be 0/'index' or 1/'columns', got {axis!r}")

  def describe(self):
    """Summary statistics (count, mean, std, min, 25%, 50%, 75%, max) for every numeric column."""
    cols: dict[str, Any] = {}
    for c in self.table.column_names:
      raw = self.table.columns[c]
      base = raw.data if isinstance(raw, MaskedArray) else raw
      if not isinstance(base, RaggedArray) and base.dtype != np.bool_:
        s = Series(raw, c)
        stats = np.array(
          [
            float(s.count()),
            float(s.mean()),
            float(s.std()),
            float(s.min()),
            float(s.quantile(0.25)),
            float(s.quantile(0.5)),
            float(s.quantile(0.75)),
            float(s.max()),
          ],
          dtype=np.float64,
        )
        cols = {**cols, c: stats}
    return DataFrame(Table(cols))

  def corr(self):
    """Pairwise Pearson correlation matrix across all numeric columns."""
    num_cols = ()
    for c in self.table.column_names:
      raw = self.table.columns[c]
      base = raw.data if isinstance(raw, MaskedArray) else raw
      if not isinstance(base, RaggedArray) and base.dtype != np.bool_:
        num_cols = (*num_cols, c)
    out: dict[str, Any] = {}
    for c2 in num_cols:
      s2 = self[c2]
      vals = np.array([self[c1].corr(s2) for c1 in num_cols], dtype=np.float64)
      out = {**out, c2: vals}
    return DataFrame(Table(out))

  def query(self, expr):
    """Select rows using a static boolean column expression."""
    return from_pandas(to_pandas(self).query(expr, level=1))

  def eval(self, expr):
    """Evaluate a static arithmetic expression or functional column assignment."""
    result = to_pandas(self).eval(expr, level=1)
    return from_pandas(result) if hasattr(result, "index") else result

  def pivot_table(self, values: str, index: str, columns: str, aggfunc="mean", *, categories=None):
    return pivot_table(self, values=values, index=index, columns=columns, aggfunc=aggfunc, categories=categories)

  def dropna(self, subset=None):
    names = self.table.column_names if subset is None else subset
    keep = np.ones(len(self.table), dtype=np.bool_)
    for name in names:
      col = self.table.columns[name]
      if isinstance(col, MaskedArray):
        keep = keep & col.valid
      elif not isinstance(col, RaggedArray) and col.dtype.kind == "f":
        keep = keep & np.logical_not(np.isnan(col))
    return self.filter(keep)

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
    return self._take(order)

  def nlargest(self, n: int, columns: str):
    return self._take(_topk_indices(self[columns], n, largest=True))

  def nsmallest(self, n: int, columns: str):
    return self._take(_topk_indices(self[columns], n, largest=False))

  def drop_duplicates(self, subset=None):
    """Keep the first row for each unique key combination in ``subset`` (default: all columns)."""
    if subset is None:
      key_names = self.table.column_names
    elif isinstance(subset, str):
      key_names = (subset,)
    else:
      key_names = tuple(subset)
    if len(key_names) == 0:
      raise ValueError("drop_duplicates() requires at least one key column")
    n = len(self.table)
    if n == 0:
      return self._take(np.empty(0, dtype=np.int64))
    key_cols = ()
    for kn in key_names:
      key_cols = (*key_cols, self.table.columns[kn])
    _, _, first_pos, _ = _factorize_composite_columns(key_cols, keep_null_group=True)
    keep_idx = np.sort(first_pos)
    return self._take(keep_idx)

  def groupby(self, key_col, n_groups=None, as_index: bool = True):
    if isinstance(key_col, (list, tuple)):
      key_names = tuple(key_col)
      if len(key_names) == 0:
        raise ValueError("groupby() requires at least one key column")
      if len(key_names) == 1:
        return self.groupby(key_names[0], n_groups=n_groups, as_index=as_index)
      key_cols = ()
      for kn in key_names:
        key_cols = (*key_cols, self.table.columns[kn])
      inv, m, first_pos, key_valid = _factorize_composite_columns(key_cols, keep_null_group=False)
      rev_u = ()
      for col in key_cols:
        raw_c = col.data if isinstance(col, MaskedArray) else col
        rev_u = (*rev_u, raw_c[first_pos])
      return GroupBy(self, inv, m, key_valid, key_names, rev_u, as_index=as_index)

    raw = self.table.columns[key_col]
    key_valid = raw.valid if isinstance(raw, MaskedArray) else None
    raw_k = raw.data if isinstance(raw, MaskedArray) else raw
    if n_groups is not None:
      return GroupBy(self, raw_k, n_groups, key_valid, key_col, None, as_index=as_index)
    u_keys, inv, kv = _factorize_column(raw)
    return GroupBy(self, inv, len(u_keys), kv, key_col, u_keys, as_index=as_index)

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
    """Compiled keyed join (``how='left'`` or ``how='inner'``) on numeric or string keys.

    Each left row matches the first valid right row with the same key.
    Bounded integer keys use a direct lookup table. Wider key ranges use
    a stable sort and binary search. Null keys never match.
    """
    if how != "left" and how != "inner":
      raise ValueError(f"merge() supports how='left' or 'inner', got {how!r}")
    lk = self.table.columns[on]
    rk = right.table.columns[on]
    lk_raw = lk.data if isinstance(lk, MaskedArray) else lk
    lk_ok = lk.valid if isinstance(lk, MaskedArray) else None
    rk_raw = rk.data if isinstance(rk, MaskedArray) else rk
    rk_ok = rk.valid if isinstance(rk, MaskedArray) else None

    if isinstance(lk_raw, RaggedArray) and isinstance(rk_raw, RaggedArray):
      n_l = len(lk_raw)
      combined = _concat_dense_or_ragged((lk_raw, rk_raw))
      _, all_codes = _factorize_ragged(combined)
      lk_raw = all_codes[:n_l]
      rk_raw = all_codes[n_l:]

    matched, right_idx, m = _merge_match_indices(lk_raw, rk_raw, lk_ok, rk_ok)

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
      r_kept_idx = right_idx[matched]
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


def merge_asof(
  left: DataFrame,
  right: DataFrame,
  on: str,
  *,
  direction: str = "backward",
  suffixes=("_x", "_y"),
) -> DataFrame:
  """Compiled nearest-key join on sorted ``on`` columns (lowering onto ``np.searchsorted``).

  Matches ``pandas.merge_asof(..., direction='backward'|'forward'|'nearest')``
  for sorted numeric keys, returning ``MaskedArray`` nulls on unmatched right
  payload columns.
  """
  if direction != "backward" and direction != "forward" and direction != "nearest":
    raise ValueError(f"direction must be 'backward', 'forward', or 'nearest', got {direction!r}")
  lk = left.table.columns[on]
  rk = right.table.columns[on]
  lk_raw = lk.data if isinstance(lk, MaskedArray) else lk
  lk_ok = lk.valid if isinstance(lk, MaskedArray) else None
  rk_is_masked = isinstance(rk, MaskedArray)
  if rk_is_masked:
    valid_r_rows = np.nonzero(rk.valid)[0]
    rk_raw = rk.data[valid_r_rows]
  else:
    valid_r_rows = None
    rk_raw = rk
  m = len(rk_raw)
  n = len(lk_raw)
  lcols = left.table.columns
  rcols = right.table.columns
  overlap = {k for k in rcols if k != on and k in lcols}
  cols = {((k + suffixes[0]) if k in overlap else k): v for k, v in lcols.items()}

  if m == 0:
    matched = np.zeros(n, dtype=np.bool_)
    for name, rcol in rcols.items():
      if name != on:
        out_name = (name + suffixes[1]) if name in overlap else name
        base = rcol.data if isinstance(rcol, MaskedArray) else rcol
        if isinstance(base, RaggedArray):
          empty_rag = RaggedArray(np.empty(0, dtype=base.values.dtype), np.zeros(n + 1, dtype=np.int64))
          cols = {**cols, out_name: MaskedArray(empty_rag, matched)}
        else:
          cols = {**cols, out_name: MaskedArray(np.zeros(n, dtype=base.dtype), matched)}
    return DataFrame(Table(cols))

  if direction == "backward":
    pos = np.searchsorted(rk_raw, lk_raw, side="right") - 1
    matched = pos >= 0
    right_idx = np.where(matched, pos, 0)
  elif direction == "forward":
    pos = np.searchsorted(rk_raw, lk_raw, side="left")
    matched = pos < m
    right_idx = np.where(matched, pos, 0)
  else:
    lo = np.searchsorted(rk_raw, lk_raw, side="right") - 1
    hi = lo + 1
    lo_clamped = np.maximum(lo, 0)
    hi_clamped = np.minimum(hi, m - 1)
    if rk_raw.dtype.kind in "iu" and lk_raw.dtype.kind in "iu":
      d_lo = lk_raw.astype(np.uint64) - rk_raw[lo_clamped].astype(np.uint64)
      d_hi = rk_raw[hi_clamped].astype(np.uint64) - lk_raw.astype(np.uint64)
    else:
      d_lo = np.abs(lk_raw - rk_raw[lo_clamped])
      d_hi = np.abs(rk_raw[hi_clamped] - lk_raw)
    use_hi = (hi < m) & ((lo < 0) | (d_hi < d_lo))
    right_idx = np.where(use_hi, hi_clamped, lo_clamped)
    matched = np.ones(n, dtype=np.bool_)

  if valid_r_rows is not None:
    right_idx = valid_r_rows[right_idx]

  if lk_ok is not None:
    matched = matched & lk_ok

  for name, rcol in rcols.items():
    if name != on:
      out_name = (name + suffixes[1]) if name in overlap else name
      gathered = rcol[right_idx]
      if isinstance(gathered, MaskedArray):
        cols = {**cols, out_name: MaskedArray(gathered.data, gathered.valid & matched)}
      else:
        cols = {**cols, out_name: MaskedArray(gathered, matched)}
  return DataFrame(Table(cols))


@dataclass(frozen=True)
class PivotTable:
  """Dense 2D pivot result returned by :func:`pivot_table` (works for dynamic column cardinalities)."""

  __parakeet_record__ = True

  index: Any
  columns: Any
  values: Any

  def __array__(self, dtype=None):
    return self.values if dtype is None else self.values.astype(dtype)


def merge(left: DataFrame, right: DataFrame, on: str, how: str = "inner", suffixes=("_x", "_y")) -> DataFrame:
  """Module-level keyed join matching ``pd.merge(left, right, on=..., how='inner')``."""
  return left.merge(right, on=on, how=how, suffixes=suffixes)


def _category_mask(raw, category):
  base = raw.data if isinstance(raw, MaskedArray) else raw
  mask = _ragged_matches(base, category) if isinstance(base, RaggedArray) else base == category
  return mask & raw.valid if isinstance(raw, MaskedArray) else mask


def _dummy_columns(raw, categories, prefix, sep, drop_first, dtype):
  if categories is None and isinstance(raw, EncodedArray) and isinstance(raw.domain, tuple):
    categories = raw.domain
  if not isinstance(categories, tuple):
    raise ValueError("get_dummies requires an explicit tuple of categories or a static string dictionary")
  out = {}
  for i, category in enumerate(categories):
    if not isinstance(category, str):
      raise TypeError("DataFrame column names require static text categories")
    if not drop_first or i > 0:
      key = category if prefix is None else prefix + sep + category
      if key in out:
        raise ValueError("duplicate dummy column name")
      mask = _category_mask(raw, category)
      out = {**out, key: mask if dtype is None else mask.astype(dtype)}
  return out


def get_dummies(
  data,
  prefix=None,
  prefix_sep="_",
  dummy_na=False,
  columns=None,
  sparse=False,
  drop_first=False,
  dtype=None,
  *,
  categories=None,
):
  """Encode known text categories as statically named columns. Unrepresented values have all-zero indicators."""
  if sparse or dummy_na:
    raise ValueError("sparse results and non-string null column names are unsupported")
  if isinstance(data, DataFrame):
    selected = columns
    if selected is None:
      selected = ()
      for key in data.table.column_names:
        raw = data.table.columns[key]
        base = raw.data if isinstance(raw, MaskedArray) else raw
        if isinstance(base, (EncodedArray, RaggedArray)):
          selected = (*selected, key)
    out = {k: v for k, v in data.table.columns.items() if k not in selected}
    for key in selected:
      labels = categories[key] if isinstance(categories, dict) else categories
      label = key if prefix is None else (prefix[key] if isinstance(prefix, dict) else prefix)
      additions = _dummy_columns(data.table.columns[key], labels, label, prefix_sep, drop_first, dtype)
      for k, v in additions.items():
        if k in out:
          raise ValueError("duplicate dummy column name")
        out = {**out, k: v}
    return DataFrame(Table(out), data.index)
  raw = data.values if isinstance(data, Series) else data
  return DataFrame(
    Table(_dummy_columns(raw, categories, prefix, prefix_sep, drop_first, dtype)),
    data.index if isinstance(data, Series) else None,
  )


def pivot_table(data: DataFrame, values: str, index: str, columns: str, aggfunc="mean", *, categories=None):
  """Dense 2D pivot table returning ``PivotTable(index, columns, values)`` via fused ``IndexScatter``."""
  u_rows, r_codes, r_ok = _factorize_column(data.table.columns[index])
  raw = data.table.columns[columns]
  if categories is None and isinstance(raw, EncodedArray) and isinstance(raw.domain, tuple):
    categories = raw.domain
  nr = len(u_rows)
  if categories is None:
    u_cols, c_codes, c_ok = _factorize_column(raw)
    nc = len(u_cols)
  else:
    if not isinstance(categories, tuple):
      raise TypeError("pivot categories must be a static tuple")
    nc = len(categories)
    c_codes = np.zeros(len(raw), dtype=np.int64)
    c_ok = np.zeros(len(raw), dtype=np.bool_)
    names = {}
    for i, label in enumerate(categories):
      if not isinstance(label, str) or label in names:
        raise ValueError("pivot categories must have unique text column names")
      names = {**names, label: True}
      match = _category_mask(raw, label)
      c_codes = np.where(match, i, c_codes)
      c_ok = c_ok | match
  flat_key = r_codes.astype(np.int64) * np.int64(nc) + c_codes.astype(np.int64)
  vcol = data.table.columns[values]
  v_raw = vcol.data if isinstance(vcol, MaskedArray) else vcol
  v_ok = vcol.valid if isinstance(vcol, MaskedArray) else None
  if v_raw.dtype.kind == "f":
    fnan = ~np.isnan(v_raw)
    v_ok = fnan if v_ok is None else (v_ok & fnan)
  mask = r_ok
  if c_ok is not None:
    mask = c_ok if mask is None else (mask & c_ok)
  if v_ok is not None:
    mask = v_ok if mask is None else (mask & v_ok)
  op_s = _norm_agg_op(aggfunc)
  n_cells = nr * nc
  if op_s == "mean":
    s = scatter_reduce(n_cells, flat_key, v_raw.astype(np.float64), op="add", where=mask)
    cnt = scatter_reduce(n_cells, flat_key, np.ones(len(flat_key), dtype=np.int64), op="add", where=mask).astype(
      np.float64
    )
    mat = np.where(cnt > 0.0, s / cnt, np.nan).reshape((nr, nc))
  elif op_s == "count":
    mat = scatter_reduce(n_cells, flat_key, np.ones(len(flat_key), dtype=np.int64), op="add", where=mask).reshape(
      (nr, nc)
    )
  elif op_s == "sum":
    mat = scatter_reduce(n_cells, flat_key, v_raw, op="add", where=mask).reshape((nr, nc))
  else:
    sc_op = "mul" if op_s == "prod" else op_s
    raw_mat = scatter_reduce(n_cells, flat_key, v_raw.astype(np.float64), op=sc_op, where=mask)
    cnt = scatter_reduce(n_cells, flat_key, np.ones(len(flat_key), dtype=np.int64), op="add", where=mask)
    mat = np.where(cnt > 0, raw_mat, np.nan).reshape((nr, nc))
  if categories is not None:
    cols = {}
    for i, label in enumerate(categories):
      cols = {**cols, label: mat[:, i]}
    return DataFrame(Table(cols), RowLabels((u_rows,), (index,)))
  return PivotTable(u_rows, u_cols, mat)


def cut(x, bins, *, right: bool = True, labels=False) -> Series:
  """Bin values into discrete interval indices ``0 .. n_bins - 1`` (like ``pd.cut(..., labels=False)``).

  ``bins`` may be an integer bin count (equal-width bins over ``[min(x), max(x)]``)
  or a sorted sequence/array of bin edges. Values outside ``[edges[0], edges[-1]]``
  become null in a :class:`~parakeet.arrow.MaskedArray`.
  """
  if labels is not False and labels is not None:
    raise ValueError("cut() currently supports integer bin codes (labels=False or labels=None)")
  vals = x.values if isinstance(x, Series) else x
  name = x.name if isinstance(x, Series) else ""
  idx_labels = x.index if isinstance(x, Series) else None
  raw = vals.data if isinstance(vals, MaskedArray) else vals
  prev_valid = vals.valid if isinstance(vals, MaskedArray) else None
  if isinstance(bins, int):
    if bins <= 0:
      raise ValueError("bins must be a positive integer")
    fraw = raw.astype(np.float64)
    fvalid = (prev_valid & ~np.isnan(fraw)) if prev_valid is not None else ~np.isnan(fraw)
    clean = fraw[fvalid]
    if len(clean) == 0:
      return Series(
        MaskedArray(np.zeros(len(raw), dtype=np.int64), np.zeros(len(raw), dtype=np.bool_)), name, idx_labels
      )
    lo = float(np.min(clean))
    hi = float(np.max(clean))
    if lo == hi:
      # Match pandas: expand both ends symmetrically for constant input so values land in the center bin.
      adj = 0.001 * abs(lo) if lo != 0.0 else 0.001
      edges = np.linspace(lo - adj, hi + adj, bins + 1)
    else:
      pad = 0.001 * (hi - lo)
      # Match pandas: compute exact equal-width interior edges first, then extend ONLY the outer edge.
      edges = np.linspace(lo, hi, bins + 1)
      if right:
        edges = np.concatenate((np.array([lo - pad], dtype=np.float64), edges[1:]))
      else:
        edges = np.concatenate((edges[:bins], np.array([hi + pad], dtype=np.float64)))
  else:
    edges = np.asarray(bins)
  n_bins = len(edges) - 1
  if right:
    idx = np.searchsorted(edges, raw, side="left") - 1
    in_range = (raw > edges[0]) & (raw <= edges[n_bins])
  else:
    idx = np.searchsorted(edges, raw, side="right") - 1
    in_range = (raw >= edges[0]) & (raw < edges[n_bins])
  valid = in_range if prev_valid is None else (in_range & prev_valid)
  safe_idx = np.where(valid, idx, 0)
  return Series(MaskedArray(safe_idx.astype(np.int64), valid), name, idx_labels)


def qcut(x, q: int) -> Series:
  """Quantile-based discretization into ``q`` equal-sized buckets ``0 .. q - 1``."""
  s = x if isinstance(x, Series) else Series(x)
  edges = np.array([s.quantile(float(k) / float(q)) for k in range(q + 1)], dtype=np.float64)
  e0 = float(edges[0])
  lo_pad = max(abs(e0) * 1e-12, 1e-12)
  edges_pad = np.concatenate((np.array([e0 - lo_pad], dtype=np.float64), edges[1:]))
  return cut(s, edges_pad, right=True)


def isna(x):
  if isinstance(x, Series):
    return x.isna()
  if isinstance(x, MaskedArray):
    return x.isna()
  if isinstance(x, RaggedArray):
    return np.zeros(len(x), dtype=np.bool_)
  return np.isnan(x) if x.dtype.kind == "f" else np.zeros(len(x), dtype=np.bool_)


def notna(x):
  if isinstance(x, Series):
    return x.notna()
  if isinstance(x, MaskedArray):
    return x.notna()
  if isinstance(x, RaggedArray):
    return np.ones(len(x), dtype=np.bool_)
  return np.logical_not(np.isnan(x)) if x.dtype.kind == "f" else np.ones(len(x), dtype=np.bool_)


def _concat_dense_or_ragged(cols):
  if len(cols) == 1:
    return cols[0]
  first = cols[0]
  if isinstance(first, RaggedArray):
    val_parts = ()
    for c in cols:
      val_parts = (*val_parts, c.values)
    vals = np.concatenate(val_parts, axis=0)
    off_parts = (np.zeros(1, dtype=np.int64),)
    acc = np.int64(0)
    for c in cols:
      o = c.offsets.astype(np.int64)
      off_parts = (*off_parts, o[1:] + acc)
      acc = acc + o[len(o) - 1]
    return RaggedArray(vals, np.concatenate(off_parts, axis=0))
  return np.concatenate(cols, axis=0)


def align_rows(left, right, nl, nr):
  if left is None or isinstance(left, RangeAxis):
    left = range_labels(nl)
  if right is None or isinstance(right, RangeAxis):
    right = range_labels(nr)
  if len(left.levels) != len(right.levels) or (len(left.levels) > 1 and left.names != right.names):
    raise ValueError("alignment needs matching MultiIndex levels and names")
  names = left.names if left.names == right.names else (None,)
  if same_rows(left, right, nl, nr):
    positions = np.arange(nl, dtype=np.int64)
    return RowLabels(left.levels, names), positions, positions
  all_levels = ()
  n_tot = nl + nr
  codes = np.zeros(n_tot, dtype=np.int64)
  n_unique = np.int64(0)
  level0_keys = None
  level0_kv = None
  is_dense_codes = True
  lvl_idx = 0
  for a, b in zip(left.levels, right.levels):
    if isinstance(a, RaggedArray) != isinstance(b, RaggedArray):
      raise TypeError("mixed string and numeric index levels require explicit conversion")
    both = _concat_dense_or_ragged((a, b))
    all_levels = (*all_levels, both)
    u_k, level_codes, kv = _factorize_column(both)
    m_k = np.int64(len(u_k))
    stride = max(np.int64(1), m_k)
    if lvl_idx == 0:
      codes = level_codes.astype(np.int64)
      n_unique = m_k
      level0_keys = u_k
      level0_kv = kv
    else:
      _, prev = _factorize_int_array(codes)
      codes = prev * stride + level_codes.astype(np.int64)
      is_dense_codes = False
    lvl_idx = lvl_idx + 1

  if n_tot == 0:
    empty = np.empty(0, dtype=np.int64)
    return RowLabels(all_levels, names).take(empty), empty, empty

  if not is_dense_codes:
    _, codes = _factorize_int_array(codes)
    n_unique = np.max(codes) + np.int64(1)

  lhs, rhs = codes[:nl], codes[nl:]
  if n_unique > 0:
    # Each occupied bucket contributes one first position. A side is
    # unique exactly when all of its rows occupy different buckets.
    lg_raw = scatter_reduce(n_unique, lhs, np.arange(nl, dtype=np.int64), op="min")
    rg_raw = scatter_reduce(n_unique, rhs, np.arange(nr, dtype=np.int64), op="min")
    has_left, has_right = lg_raw < nl, rg_raw < nr
    if np.sum(has_left) == nl and np.sum(has_right) == nr:
      lg = np.where(has_left, lg_raw, nl)
      rg = np.where(has_right, rg_raw, nr)
      if lvl_idx == 1 and level0_kv is None:
        return RowLabels((level0_keys,), names), lg, rg
      rows = np.where(has_left, lg, nl + rg)
      return RowLabels(all_levels, names).take(rows), lg, rg

  lorder, rorder = np.argsort(lhs, kind="mergesort"), np.argsort(rhs, kind="mergesort")
  keys = np.arange(n_unique, dtype=np.int64) if (n_unique > 0 and level0_kv is None) else np.unique(codes)
  ls, rs = lhs[lorder], rhs[rorder]
  lstart, lend = np.searchsorted(ls, keys), np.searchsorted(ls, keys, side="right")
  rstart, rend = np.searchsorted(rs, keys), np.searchsorted(rs, keys, side="right")
  lc, rc = lend - lstart, rend - rstart
  offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(np.maximum(1, lc) * np.maximum(1, rc))))
  count = offsets[-1]
  lg = np.empty(count, dtype=np.int64)
  rg = np.empty(count, dtype=np.int64)
  rows = np.empty(count, dtype=np.int64)
  for i in range(len(keys)):
    for j in range(offsets[i], offsets[i + 1]):
      width = max(rc[i], 1)
      p = j - offsets[i]
      l = lorder[lstart[i] + p // width] if lc[i] else nl
      r = rorder[rstart[i] + p % width] if rc[i] else nr
      lg[j], rg[j] = l, r
      rows[j] = l if lc[i] else nl + r
  return RowLabels(all_levels, names).take(rows), lg, rg


def _concat_col_seq(cols):
  if len(cols) == 1:
    return cols[0]
  has_masked = False
  for c in cols:
    if isinstance(c, MaskedArray):
      has_masked = True
  if has_masked:
    data_parts = ()
    valid_parts = ()
    for c in cols:
      if isinstance(c, MaskedArray):
        data_parts = (*data_parts, c.data)
        valid_parts = (*valid_parts, c.valid)
      else:
        data_parts = (*data_parts, c)
        valid_parts = (*valid_parts, np.ones(len(c), dtype=np.bool_))
    return MaskedArray(_concat_dense_or_ragged(data_parts), np.concatenate(valid_parts, axis=0))
  return _concat_dense_or_ragged(cols)


def _concat_indices(objs):
  has_any_index = False
  for o in objs:
    if o.index is not None:
      has_any_index = True
  if not has_any_index:
    return None
  norm = ()
  for o in objs:
    idx = o.index
    n_o = len(o)
    if idx is None or isinstance(idx, RangeAxis):
      norm = (*norm, range_labels(n_o))
    else:
      norm = (*norm, idx)
  first = norm[0]
  n_levels = len(first.levels)
  names = first.names
  for idx in norm[1:]:
    if len(idx.levels) != n_levels:
      raise ValueError("concat() requires matching index level counts")
    if idx.names != names:
      names = (None,) * n_levels
  levels = ()
  for lv, _ in enumerate(first.levels):
    parts = ()
    for idx in norm:
      parts = (*parts, idx.levels[lv])
    levels = (*levels, _concat_dense_or_ragged(parts))
  return RowLabels(levels, names)


def _missing_col_like(sample, n: int):
  base = sample.data if isinstance(sample, MaskedArray) else sample
  if isinstance(base, RaggedArray):
    empty_rag = RaggedArray(np.empty(0, dtype=base.values.dtype), np.zeros(n + 1, dtype=np.int64))
    return MaskedArray(empty_rag, np.zeros(n, dtype=np.bool_))
  if isinstance(sample, MaskedArray):
    return MaskedArray(np.zeros(n, dtype=base.dtype), np.zeros(n, dtype=np.bool_))
  return np.full(n, np.nan, dtype=np.float64)


def concat(objs) -> DataFrame | Series:
  """Concatenate a sequence of :class:`DataFrame`s or :class:`Series` along axis 0."""
  seq = tuple(objs)
  if not seq:
    raise ValueError("concat() requires at least one DataFrame or Series")
  first = seq[0]
  out_index = _concat_indices(seq)
  if isinstance(first, DataFrame):
    all_names: tuple[str, ...] = ()
    sample_cols: dict[str, Any] = {}
    for o in seq:
      for k in o.table.column_names:
        if k not in sample_cols:
          all_names = (*all_names, k)
          sample_cols = {**sample_cols, k: o.table.columns[k]}
    out_cols: dict[str, Any] = {}
    for k in all_names:
      parts = ()
      has_missing_float = False
      for o in seq:
        if k in o.table.columns:
          parts = (*parts, o.table.columns[k])
        else:
          filler = _missing_col_like(sample_cols[k], len(o))
          if not isinstance(filler, MaskedArray):
            has_missing_float = True
          parts = (*parts, filler)
      if has_missing_float:
        fparts = ()
        for p in parts:
          if isinstance(p, MaskedArray):
            fparts = (*fparts, MaskedArray(p.data.astype(np.float64), p.valid))
          else:
            fparts = (*fparts, p.astype(np.float64))
        out_cols = {**out_cols, k: _concat_col_seq(fparts)}
      else:
        out_cols = {**out_cols, k: _concat_col_seq(parts)}
    return DataFrame(Table(out_cols), out_index)
  if isinstance(first, Series):
    parts = ()
    for o in seq:
      parts = (*parts, o.values)
    return Series(_concat_col_seq(parts), first.name, out_index)
  raise TypeError(f"concat() expects DataFrame or Series objects, got {type(first).__name__}")


def _is_missing_scalar(item: Any) -> bool:
  if item is None:
    return True
  if isinstance(item, (float, np.floating)):
    return bool(np.isnan(item))
  return type(item).__name__ == "NAType"


def _import_categorical_domain(categories: Any) -> tuple[np.ndarray | RaggedArray, str]:
  """Convert pandas Categorical categories into a Parakeet dictionary domain and Arrow format."""
  cat_dtype = getattr(categories, "dtype", None)
  if isinstance(cat_dtype, np.dtype) and cat_dtype.kind in "biuf" and cat_dtype in _arrow.DTYPE_TO_ARROW:
    return np.asarray(categories), _arrow.DTYPE_TO_ARROW[cat_dtype].decode("ascii")
  arr = np.asarray(categories)
  if arr.dtype.kind in "biuf" and arr.dtype in _arrow.DTYPE_TO_ARROW:
    return arr, _arrow.DTYPE_TO_ARROW[arr.dtype].decode("ascii")
  if arr.dtype == object or arr.dtype.kind in "SU":
    n = len(arr)
    if n == 0:
      return RaggedArray(np.empty(0, dtype=np.uint8), np.zeros(1, dtype=np.int64)), "U"
    raw_items = arr.tolist()
    has_str = False
    has_bytes = False
    chunks: list[bytes] = []
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    pos = 0
    for idx, item in enumerate(raw_items):
      if isinstance(item, str):
        has_str = True
        b = item.encode("utf-8")
      elif isinstance(item, bytes):
        has_bytes = True
        b = item
      else:
        raise TypeError("categorical labels must be numeric, UTF-8 or binary")
      chunks.append(b)
      pos += len(b)
      offsets[idx + 1] = pos
    if has_str and has_bytes:
      raise TypeError("mixed binary and UTF-8 categorical labels require explicit conversion")
    joined = b"".join(chunks)
    values = np.frombuffer(joined, dtype=np.uint8).copy() if joined else np.empty(0, dtype=np.uint8)
    return RaggedArray(values, offsets), ("Z" if has_bytes else "U")
  raise TypeError("categorical labels must be numeric, UTF-8 or binary")


def _import_pandas_column(col: Any) -> np.ndarray | MaskedArray | RaggedArray | EncodedArray:
  """Import a single pandas 2.x or 3+ Series / column with zero-copy Arrow when available."""
  dtype = getattr(col, "dtype", None)
  if type(dtype).__name__ == "CategoricalDtype":
    categorical = getattr(col, "array", col)
    codes = np.asarray(categorical.codes)
    domain, value_format = _import_categorical_domain(categorical.categories)
    null_mode = "negative" if codes.dtype.kind == "i" else ""
    return EncodedArray(codes, domain, None, value_format, bool(categorical.ordered), null_mode)
  if hasattr(col, "__arrow_c_array__"):
    return _arrow.from_arrow(col)
  dtype = getattr(col, "dtype", None)
  if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
    return np.asarray(col)
  ext = getattr(col, "array", None)
  if ext is not None:
    if hasattr(ext, "__arrow_c_array__"):
      return _arrow.from_arrow(ext)
    # ExtensionArray exposes this public conversion even on pandas versions
    # predating direct Arrow PyCapsules. A missing optional bridge can use
    # pandas' public nullable-array conversion below.
    to_arrow = getattr(ext, "__arrow_array__", None)
    if to_arrow is not None:
      try:
        column = to_arrow()
      except ImportError as error:
        if error.name != "pyarrow":
          raise
      else:
        return _arrow.from_arrow(column)
    dtype = getattr(getattr(ext, "dtype", None), "numpy_dtype", None)
    if dtype is not None and np.dtype(dtype).kind in "biuf":
      valid = ~np.asarray(ext.isna(), dtype=np.bool_)
      if valid.all():
        return ext.to_numpy(dtype=dtype, copy=False)
      data = ext.to_numpy(dtype=dtype, na_value=0)
      return MaskedArray(data, valid)
  arr = np.asarray(col)
  if arr.dtype.kind in "biuf":
    return arr
  if arr.dtype.kind == "M":
    ns = arr.astype("datetime64[ns]").view(np.int64)
    nat = np.int64(-(1 << 63))
    valid = ns != nat
    return MaskedArray(ns, valid) if not bool(valid.all()) else ns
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


def _pandas_column_names(columns) -> list[tuple[Any, str]]:
  """Validate column labels map injectively to distinct string names (#452)."""
  pairs: list[tuple[Any, str]] = []
  seen: dict[str, Any] = {}
  for c in columns:
    name = str(c)
    if name in seen:
      raise ValueError(
        f"pandas DataFrame column labels {seen[name]!r} and {c!r} collide as {name!r}; "
        "rename columns to distinct strings before importing"
      )
    seen[name] = c
    pairs.append((c, name))
  return pairs


def from_pandas(obj: Any) -> Series | DataFrame:
  """Import a pandas ``Series`` or ``DataFrame`` (zero-copy via Arrow on pandas 3+,
  with nullable ExtensionArray / string / NumPy adapter on pandas 2.x)."""
  if isinstance(obj, (Series, DataFrame)):
    return obj
  if isinstance(obj, Table):
    return DataFrame(obj)
  col_pairs = _pandas_column_names(obj.columns) if hasattr(obj, "columns") else None
  row_index = from_index(obj.index) if hasattr(obj, "index") and hasattr(obj.index, "nlevels") else None
  if isinstance(row_index, RowLabels):
    if col_pairs is not None:
      cols = {name: _import_pandas_column(obj[c]) for c, name in col_pairs}
      return DataFrame(Table(cols, _num_rows=0 if cols else len(obj)), row_index)
    return Series(_import_pandas_column(obj), str(getattr(obj, "name", "") or ""), row_index)
  # pandas' Arrow exporter can normalize distinct Python str and bytes
  # categories to the same binary label. Inspect categorical domains while
  # their original label types and ordering are still available.
  if type(getattr(obj, "dtype", None)).__name__ == "CategoricalDtype":
    return Series(_import_pandas_column(obj), name=str(getattr(obj, "name", "") or ""), index=row_index)
  if col_pairs is not None and any(type(dt).__name__ == "CategoricalDtype" for dt in obj.dtypes):
    cols = {name: _import_pandas_column(obj[c]) for c, name in col_pairs}
    return DataFrame(Table(cols, _num_rows=0 if cols else len(obj)), row_index)
  # Fast zero-copy path for plain NumPy-backed pandas DataFrames / Series (avoids PyArrow
  # C-stream export and bool bit-packing/unpacking overhead on pandas 2.x/3+ with PyArrow).
  if (
    col_pairs is not None
    and hasattr(obj, "dtypes")
    and all(isinstance(dt, np.dtype) and dt.kind in "biuf" for dt in obj.dtypes)
  ):
    cols = {name: np.asarray(obj[c]) for c, name in col_pairs}
    return DataFrame(Table(cols, _num_rows=0 if cols else len(obj)), row_index)
  if col_pairs is None:
    dt = getattr(obj, "dtype", None)
    if isinstance(dt, np.dtype) and dt.kind in "biuf":
      return Series(np.asarray(obj), name=str(getattr(obj, "name", "") or ""), index=row_index)
  if hasattr(obj, "__arrow_c_stream__") or hasattr(obj, "__arrow_c_array__"):
    imported = _arrow.from_arrow(obj)
    if isinstance(imported, Table):
      return DataFrame(imported, row_index)
    return Series(imported, name=str(getattr(obj, "name", "") or ""), index=row_index)
  # Capability-detected fallback for pandas 2.x DataFrames / Series
  if col_pairs is not None and hasattr(obj, "__getitem__"):
    cols = {name: _import_pandas_column(obj[c]) for c, name in col_pairs}
    return DataFrame(Table(cols, _num_rows=0 if cols else len(obj)), row_index)
  if hasattr(obj, "array") or hasattr(obj, "__array__"):
    return Series(_import_pandas_column(obj), name=str(getattr(obj, "name", "") or ""), index=row_index)
  raise TypeError(f"cannot import {type(obj).__module__}.{type(obj).__name__} via from_pandas()")


def _col_to_pandas_values(v: Any):
  if isinstance(v, EncodedArray):
    import pandas as pd

    if isinstance(v.domain, RaggedArray):
      values = [bytes(v.domain[i]) for i in range(len(v.domain))]
      categories = [s.decode("utf-8") for s in values] if v.value_format in ("u", "U") else values
    else:
      categories = v.domain
    if v.valid is None:
      codes = v.codes
    else:
      codes = np.where(v.valid, v.codes.astype(np.int64), -1)
    return pd.Categorical.from_codes(codes, categories=categories, ordered=v.ordered)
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
    if data.dtype.kind in "iu":
      import pandas as pd

      return pd.arrays.IntegerArray(np.array(data, copy=True), np.array(~valid, dtype=np.bool_))
    if data.dtype == np.bool_:
      import pandas as pd

      return pd.arrays.BooleanArray(np.array(data, copy=True), np.array(~valid, dtype=np.bool_))
    arr = data.astype(object, copy=True)
    arr[~valid] = None
    return arr
  if isinstance(v, RaggedArray):
    is_utf8 = v.values.dtype == np.uint8
    return [bytes(v[i]).decode("utf-8", errors="replace") if is_utf8 else v[i] for i in range(len(v))]
  return np.asarray(v)


def to_pandas(obj: Series | DataFrame | Table | MaskedArray | PivotTable):
  """Convert a Parakeet :class:`DataFrame`, :class:`Series`, :class:`Table`, or
  :class:`MaskedArray` to a pandas object (requires ``pandas`` installed)."""
  import pandas as _pd

  if isinstance(obj, PivotTable):
    return _pd.DataFrame(obj.values, index=_col_to_pandas_values(obj.index), columns=_col_to_pandas_values(obj.columns))
  if isinstance(obj, DataFrame):
    if obj.index is not None:
      result = to_pandas(obj.table)
      result.index = to_index(obj.index)
      return result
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
    if obj.na_mode == "float" and isinstance(obj.values, MaskedArray) and isinstance(obj.values.data, np.ndarray):
      data = obj.values.data
      raw = data if obj.values.valid.all() else np.where(obj.values.valid, data, np.nan)
    else:
      raw = _col_to_pandas_values(obj.values)
    return _pd.Series(raw, index=None if obj.index is None else to_index(obj.index), name=obj.name or None)
  if isinstance(obj, MaskedArray):
    return to_pandas(Series(obj))
  raise TypeError(f"to_pandas() does not accept {type(obj).__name__}")


def update_inplace(target, result):
  """Apply returned columns to a native pandas frame with an identical row index."""
  import pandas as pd

  if type(target) is not pd.DataFrame or not isinstance(result, DataFrame):
    raise TypeError("update_inplace expects a native pandas DataFrame and a returned Parakeet DataFrame")
  converted = to_pandas(result)
  if not target.columns.is_unique or not converted.columns.is_unique:
    raise ValueError("writeback requires unique column names")
  if not target.index.identical(converted.index):
    raise ValueError("writeback requires identical row indexes")
  # Stage assignments on a separate frame before applying the same block of columns.
  columns = list(converted.columns)
  if columns:
    staged = target.copy(deep=False)
    staged[columns] = converted
    target[columns] = staged[columns]
  return target


def _make_series(data, name: str = ""):
  return Series.from_array(data, name=name)


def _make_dataframe(data):
  return DataFrame(data)


def _register_optional_pandas() -> None:
  """Register real ``pandas.*`` callables if ``pandas`` is already imported (lazy, zero hard dep)."""
  import sys

  _pd = sys.modules.get("pandas")
  if _pd is None:
    return
  from .lib.core import source as _source

  for pd_name, parakeet_fn in (
    ("merge", merge),
    ("merge_asof", merge_asof),
    ("concat", concat),
    ("cut", cut),
    ("qcut", qcut),
    ("get_dummies", get_dummies),
    ("pivot_table", pivot_table),
    ("isna", isna),
    ("isnull", isna),
    ("notna", notna),
    ("notnull", notna),
    ("Series", _make_series),
    ("DataFrame", _make_dataframe),
  ):
    target = getattr(_pd, pd_name, None)
    if target is not None:
      _source(target, name=f"pandas.{pd_name}")(parakeet_fn)


register_expressions(DataFrame, Series, MaskedArray)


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
  "DatetimeAccessor",
  "EWM",
  "Expanding",
  "GroupBy",
  "PivotTable",
  "Rolling",
  "Series",
  "SeriesGroupBy",
  "StringAccessor",
  "api_info",
  "concat",
  "cut",
  "from_pandas",
  "get_dummies",
  "isna",
  "merge",
  "merge_asof",
  "notna",
  "pivot_table",
  "qcut",
  "supported",
  "to_pandas",
  "update_inplace",
  "unsupported",
]
