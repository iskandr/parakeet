"""Regression tests for GitHub issue #407: boolean and fancy selection on nested
RaggedArray values (both eagerly in Python and inside ``@par.jit``)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest

import parakeet as par
from parakeet.arrow import MaskedArray, Table
from parakeet.encoded import EncodedArray
from parakeet.ragged import RaggedArray


class _Point(NamedTuple):
  x: np.ndarray
  y: np.ndarray


def _nested_to_list(r):
  if isinstance(r, RaggedArray):
    return [_nested_to_list(r[i]) for i in range(len(r))]
  if isinstance(r, np.ndarray):
    return r.tolist()
  return r


@par.jit
def _jit_mask_select(r, mask):
  return r[mask]


@par.jit
def _jit_mask_select_row0(r, mask):
  return r[mask][0]


@par.jit
def _jit_fancy_select(r, indices):
  return r[indices]


def test_nested_ragged_boolean_and_fancy_selection_eager_and_jit():
  # Exact shape from issue #407: [[[1, 2], [3]], [], [[4]]]
  inner = RaggedArray.from_sequences([[1, 2], [3], [4]], dtype=np.int64)
  outer = RaggedArray(inner, np.array([0, 2, 2, 3], dtype=np.int64))
  mask = np.array([True, False, False])

  # Eager Python selection
  sel = outer[mask]
  assert isinstance(sel, RaggedArray)
  assert isinstance(sel.values, RaggedArray)
  assert _nested_to_list(sel) == [[[1, 2], [3]]]
  assert _nested_to_list(sel[0]) == [[1, 2], [3]]

  # Python list bool mask & empty mask
  assert _nested_to_list(outer[[True, False, True]]) == [[[1, 2], [3]], [[4]]]
  empty = outer[np.array([False, False, False])]
  assert len(empty) == 0
  assert isinstance(empty.values, RaggedArray)
  assert len(empty.values) == 0

  # Eager integer fancy indexing (including duplicates & negative indices)
  fancy = outer[[2, 1, 0, -1]]
  assert _nested_to_list(fancy) == [[[4]], [], [[1, 2], [3]], [[4]]]
  assert len(outer[[]]) == 0
  with pytest.raises(IndexError):
    _ = outer[[0, 5]]

  # Compiled @par.jit boolean and fancy selection
  jit_sel = _jit_mask_select(outer, mask)
  assert _nested_to_list(jit_sel) == [[[1, 2], [3]]]
  assert _nested_to_list(_jit_mask_select_row0(outer, mask)) == [[1, 2], [3]]
  assert _nested_to_list(_jit_mask_select(outer, np.array([False, False, False]))) == []
  assert _nested_to_list(_jit_mask_select(outer, np.array([True, False, True]))) == [[[1, 2], [3]], [[4]]]
  assert _nested_to_list(_jit_fancy_select(outer, np.array([2, 1, 0, -1], dtype=np.int64))) == [
    [[4]],
    [],
    [[1, 2], [3]],
    [[4]],
  ]


def test_depth3_nested_ragged_selection_eager_and_jit():
  # [[[[1, 2]], []], [], [[[3], [4, 5]]]]
  lvl1 = RaggedArray.from_sequences([[1, 2], [3], [4, 5]], dtype=np.int64)
  lvl2 = RaggedArray(lvl1, np.array([0, 1, 1, 3], dtype=np.int64))
  lvl3 = RaggedArray(lvl2, np.array([0, 2, 2, 3], dtype=np.int64))
  mask = np.array([True, False, True])
  expected = [[[[1, 2]], []], [[[3], [4, 5]]]]

  assert _nested_to_list(lvl3[mask]) == expected
  assert _nested_to_list(_jit_mask_select(lvl3, mask)) == expected
  assert _nested_to_list(_jit_mask_select(lvl3, np.array([False, True, False]))) == [[]]


def test_ragged_multid_masked_encoded_and_record_payloads():
  mask = np.array([True, False, True])

  # 2-D trailing payload (N, 2)
  vals2d = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
  r2d = RaggedArray(vals2d, np.array([0, 2, 2, 3], dtype=np.int64))
  for got in (r2d[mask], _jit_mask_select(r2d, mask)):
    assert len(got) == 2
    np.testing.assert_array_equal(got[0], vals2d[:2])
    np.testing.assert_array_equal(got[1], vals2d[2:3])

  # MaskedArray payload
  ma = MaskedArray(np.array([10, 20, 30], dtype=np.int64), np.array([True, False, True]))
  rma = RaggedArray(ma, np.array([0, 2, 2, 3], dtype=np.int64))
  for got in (rma[mask], _jit_mask_select(rma, mask)):
    assert isinstance(got.values, MaskedArray)
    np.testing.assert_array_equal(got.values.data, [10, 20, 30])
    np.testing.assert_array_equal(got.values.valid, [True, False, True])

  # EncodedArray payload (including null_mode="negative")
  enc = EncodedArray(np.array([0, -1, 1], dtype=np.int8), ("cat", "dog"), None, "u", False, "negative")
  renc = RaggedArray(enc, np.array([0, 2, 2, 3], dtype=np.int64))
  for got in (renc[mask], _jit_mask_select(renc, mask)):
    assert isinstance(got.values, EncodedArray)
    np.testing.assert_array_equal(got.values.codes, [0, -1, 1])
    assert got.values.domain == ("cat", "dog")
    assert got.values.null_mode == "negative"
  assert len(renc[np.array([False, False, False])].values.codes) == 0

  # NamedTuple record payload
  pts = _Point(np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0]))
  rpts = RaggedArray(pts, np.array([0, 2, 2, 3], dtype=np.int64))
  for got in (rpts[mask], _jit_mask_select(rpts, mask)):
    assert isinstance(got.values, _Point)
    np.testing.assert_array_equal(got.values.x, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(got.values.y, [4.0, 5.0, 6.0])

  # Table payload (eager)
  tbl = Table({"a": np.array([1, 2, 3]), "b": np.array([4.0, 5.0, 6.0])})
  rtbl = RaggedArray(tbl, np.array([0, 2, 2, 3], dtype=np.int64))
  sel_tbl = rtbl[mask]
  assert isinstance(sel_tbl.values, Table)
  np.testing.assert_array_equal(sel_tbl.values["a"], [1, 2, 3])

  # arrow_format preserved across eager boolean / empty selection
  raw_u8 = np.frombuffer(b"abccde", dtype=np.uint8)
  rstr = RaggedArray(raw_u8, np.array([0, 2, 3, 6], dtype=np.int64), arrow_format="U")
  assert rstr[mask].arrow_format == "U"
  assert rstr[np.array([False, False, False])].arrow_format == "U"
  np.testing.assert_array_equal(_jit_mask_select(rstr, mask).values, np.frombuffer(b"abcde", dtype=np.uint8))


def test_from_awkward_issue_407_reproducer():
  ak = pytest.importorskip("awkward")
  from parakeet.sequence_inputs import from_awkward

  a = ak.Array([[[1, 2], [3]], [], [[4]]])
  mask = np.array([True, False, False])
  expected = a[mask][0].to_list()
  r = from_awkward(a)

  assert _nested_to_list(r[mask][0]) == expected
  assert _nested_to_list(_jit_mask_select_row0(r, mask)) == expected
