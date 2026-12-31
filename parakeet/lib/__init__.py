"""The library of functions available inside compiled code."""

from . import (  # noqa: F401, I001  (index_lib overrides pure.searchsorted)
  adverbs,
  builtins_lib,
  bytes_lib,
  complex_lib,
  einops_lib,
  expand_lib,
  linalg_lib,
  numpy_lib,
  pure,
  index_lib,
  ragged_lib,
  random_lib,
  spatial_lib,
  wavefront_lib,
)
from .core import (
  FUNCTIONS,
  METHODS,
  NAMES,
  PROPERTIES,
  array_literal,
  build_map,
  call_ufunc,
  convert,
  invoke,
  lookup,
  lookup_method,
  lookup_property,
  suggest_attribute,
  unsupported_message,
)
from .numpy_lib import matmul


def contains(el, container, item):
  """`item in container` for tuples, lists, sets, dicts, records, strings, and arrays."""
  from ..errors import TypeInferenceError
  from ..frontend import local_dicts, local_groups, local_sets
  from ..index import FrozenHashTable, SortedIndex
  from ..ndtypes import WeakBool
  from ..syntax import ir, ops
  from ..syntax.values import ArrayVal, ListVal, RangeVal, describe

  if isinstance(container, local_groups.GroupMap):
    _, row = local_groups.lookup(el, container, item)
    return ops.cmp("ge", row, ops.ZERO)
  if isinstance(container, local_sets.LocalSet):
    return local_sets.contains(el, container, item)
  if isinstance(container, local_dicts.LocalDict):
    return local_dicts.contains(el, container, item)
  if isinstance(container, SortedIndex):
    return index_lib._sorted_index_contains(el, container, item)
  if isinstance(container, FrozenHashTable):
    return index_lib._hashtable_contains(el, container, item)
  cfn = el._record_dunder(container, "__contains__")
  if cfn is not None:
    return el.call_user(el.lift(cfn), [container, item], {}, None)
  if isinstance(container, dict):
    tracker = getattr(el, "_input_tracker", None)
    if isinstance(item, str):
      present = item in container
      if tracker is not None:
        if present:
          tracker.note_key_present(container, item)
        else:
          tracker.note_key_absent(container, item)
      return ir.Const(present, WeakBool)
    if tracker is not None:
      tracker.mark_opaque(container)
    if not container and id(container) in el._dict_origins:
      return ir.Const(False, WeakBool)
    if el._is_byte_value(item) and all(isinstance(k, str) and len(k) == 1 and ord(k) < 128 for k in container):
      lut = el._char_dict_lut({k: True for k in container}, item, default=False)
      if lut is not None:
        return lut
    raise el.error(
      TypeInferenceError,
      f"'in <dict>' requires a compile-time string key (or ASCII byte for single-char dicts), got {describe(item)}",
    )
  if isinstance(container, (set, frozenset)):
    if isinstance(item, str) or item is None:
      return ir.Const(item in container, WeakBool)
    if isinstance(item, ir.Const):
      return ir.Const(item.value in container, WeakBool)
    if (
      el._is_byte_value(item)
      and container
      and all(isinstance(k, str) and len(k) == 1 and ord(k) < 128 for k in container)
    ):
      lut = el._char_dict_lut({k: True for k in container}, item, default=False)
      if lut is not None:
        return lut
    acc = ops.FALSE
    for x in sorted(container, key=lambda v: (type(v).__name__, str(v))):
      acc = ops.lor(acc, el.truth(el.compare(_EQ, item, el.lift(x))))
    return acc
  if isinstance(container, ListVal):
    container = tuple(container.items)
  if isinstance(container, tuple):
    acc = ops.FALSE
    for x in container:
      acc = ops.lor(acc, el.truth(el.compare(_EQ, item, x)))
    return acc
  if isinstance(container, str):
    if isinstance(item, str):
      return ir.Const(item in container, WeakBool)
    acc = ops.FALSE
    for ch in container:
      acc = ops.lor(acc, el.truth(el.compare(_EQ, item, ch)))
    return acc
  if isinstance(container, RangeVal):
    container = el.range_array(container)
  if isinstance(container, ArrayVal):
    from ..prims import UFUNCS

    return numpy_lib.any_(el, el.apply_ufunc(UFUNCS["eq"], [container, item]))
  from ..errors import TypeInferenceError
  from ..syntax.values import describe

  raise el.error(TypeInferenceError, f"argument of type {describe(container)} is not iterable")


import ast as _ast  # noqa: E402

_EQ = _ast.Eq()
_NE = _ast.NotEq()

__all__ = [
    "FUNCTIONS", "METHODS", "NAMES", "PROPERTIES", "array_literal", "build_map", "call_ufunc",
    "contains", "convert", "invoke", "lookup", "lookup_method", "lookup_property", "matmul",
    "suggest_attribute", "unsupported_message",
]  # fmt: skip
