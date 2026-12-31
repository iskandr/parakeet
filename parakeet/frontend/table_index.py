"""Row-label alignment using shared factorization of the index levels."""

from dataclasses import dataclass

import numpy as np

from ..arrow import MaskedArray
from ..lib.core import register
from ..ndtypes import WeakBool
from ..ragged import RaggedArray
from ..syntax import ir


@dataclass(frozen=True)
class RowLabels:
  __parakeet_record__ = True

  levels: tuple
  names: tuple

  def take(self, rows):
    selected = ()
    for level in self.levels:
      selected = (*selected, level[rows])
    return RowLabels(selected, self.names)


@dataclass(frozen=True)
class RangeAxis:
  """An unnamed zero-based pandas row axis, represented by its extent."""

  __parakeet_record__ = True
  size: int

  def take(self, rows):
    return RowLabels((np.arange(self.size, dtype=np.int64)[rows],), (None,))


def matching_extent(left, right):
  return left == right


@register(matching_extent)
def _known_matching_extent(el, left, right):
  """Select a dense result only when the staged input extents are provably equal."""
  return ir.Const(ir.same(left, right), WeakBool)


def shared_labels(left, right):
  if left.names != right.names or len(left.levels) != len(right.levels):
    return False
  for a, b in zip(left.levels, right.levels):
    if isinstance(a, RaggedArray) and isinstance(b, RaggedArray):
      if not (a.values is b.values and a.offsets is b.offsets):
        return False
    elif a is not b:
      return False
  return True


def from_index(index):
  from ..pandas import _import_pandas_column

  if type(index).__name__ == "RangeIndex" and index.start == 0 and index.step == 1 and index.name is None:
    return RangeAxis(len(index))
  levels = []
  for n in range(index.nlevels):
    labels = index.get_level_values(n)
    if labels.hasnans:
      raise TypeError("null index labels require explicit filling before alignment")
    values = _import_pandas_column(np.asarray(labels))
    levels.append(values)
  return RowLabels(tuple(levels), tuple(index.names))


def to_index(labels):
  import pandas as pd

  from ..pandas import _col_to_pandas_values

  if isinstance(labels, RangeAxis):
    return pd.RangeIndex(labels.size)
  levels = [_col_to_pandas_values(level) for level in labels.levels]
  if len(levels) == 1:
    return pd.Index(levels[0], name=labels.names[0])
  return pd.MultiIndex.from_arrays(levels, names=labels.names)


def range_labels(size):
  return RowLabels((np.arange(size, dtype=np.int64),), (None,))


def same_rows(left, right, nl, nr):
  if nl != nr:
    return False
  if (left is None or isinstance(left, RangeAxis)) and (right is None or isinstance(right, RangeAxis)):
    return True
  if left is None or isinstance(left, RangeAxis):
    left = range_labels(nl)
  if right is None or isinstance(right, RangeAxis):
    right = range_labels(nr)
  if len(left.levels) != len(right.levels):
    return False
  for a, b in zip(left.levels, right.levels):
    if isinstance(a, RaggedArray) and isinstance(b, RaggedArray):
      if len(a.values) != len(b.values) or not np.all(a.offsets == b.offsets) or not np.all(a.values == b.values):
        return False
    elif isinstance(a, RaggedArray) or isinstance(b, RaggedArray):
      return False
    elif not np.all(a == b):
      return False
  return True


def gather_numeric(values, rows):
  data = values.data if isinstance(values, MaskedArray) else values
  valid = values.valid if isinstance(values, MaskedArray) else np.ones(len(data), dtype=np.bool_)
  return MaskedArray(
    np.concatenate((data, np.zeros(1, dtype=data.dtype)))[rows],
    np.concatenate((valid, np.zeros(1, dtype=np.bool_)))[rows],
  )
