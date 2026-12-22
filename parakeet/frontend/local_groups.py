"""Build local posting lists and freeze them into an insertion-ordered key index and CSR."""

import ast

import numpy as np

from ..errors import TypeInferenceError, UnsupportedError
from ..ndtypes import UInt64
from ..syntax import ir, ops
from ..syntax.ops import ONE, ZERO, I
from . import byte_keys, local_sets

_SIGN_BIT_U64 = ir.Const(1 << 63, UInt64)


class GroupMap:
  def __init__(self, el, node, factory):
    self.factory = factory
    self.block, self.scope = el.block, el.scope
    self.outer_conditions = set(el.node_stack)
    self.write_conditions = set()
    self.origin = (el.frame.path, id(node), "group_schema")
    self.schema = el.hint_get(self.origin)
    self.bytes = byte_keys.BytePool(el) if self.schema and self.schema[0] == "bytes" else None
    self.key_columns = tuple(el._alloc_vec(t, []) for t in self.schema[1]) if self.schema else ()
    self.values = el._alloc_vec(self.schema[2], []) if self.schema else None
    self.created_loops = {ctx for frame in el.frames for ctx in frame.loops}
    self.writes = set()
    self.first_read = None
    self.snapshots = []
    self.parallel_depth = el.par_depth


class BucketWriter:
  def __init__(self, groups, key):
    self.groups, self.key = groups, key


class Entries:
  def __init__(self, keys, offsets, values, permutation, slots, tuple_keys, *, perm_builder=None):
    self.keys, self.offsets, self.values, self.permutation, self.slots = keys, offsets, values, permutation, slots
    self.tuple_keys = tuple_keys
    self._perm_builder = perm_builder

  def get_permutation(self, el):
    if self.permutation is not None:
      return self.permutation
    return self._perm_builder(el)

  def key_at(self, el, i):
    perm = self.get_permutation(el)
    row = el.elem(perm, (i,))
    cols = tuple(el.elem(col, (row,)) for col in self.keys)
    if self.tuple_keys == "bytes":
      offset = self.byte_offsets
      k = cols[0]
      return el.getitem(self.byte_arena, slice(el.elem(offset, (k,)), el.elem(offset, (ops.iadd(k, ONE),))))
    return cols if self.tuple_keys else cols[0]

  def bucket(self, el, ordinal):
    if self.offsets is None:
      return el.elem(self.values, (ordinal,))
    lower = el.elem(self.offsets, (ordinal,))
    upper = el.elem(self.offsets, (ops.iadd(ordinal, ONE),))
    return el.getitem(self.values, slice(lower, upper))


class Items:
  def __init__(self, entries):
    self.entries = entries


def add(el, groups, key, value):
  if groups.first_read is not None:
    raise el.error(UnsupportedError, f"defaultdict cannot be mutated after its first read at line {groups.first_read}")
  if groups.parallel_depth != el.par_depth:
    raise el.error(UnsupportedError, "concurrent mutation of one defaultdict is unsupported")
  is_bytes = byte_keys.is_bytes(key)
  words = (ZERO,) if is_bytes else (key if isinstance(key, tuple) else (key,))
  if not words or any(not isinstance(k, ir.Expr) or k.type.kind not in "iub" for k in words):
    raise el.error(UnsupportedError, "defaultdict keys require integers or fixed tuples of integers")
  if (
    not isinstance(value, ir.Expr) or value.type.kind not in "iubf" or groups.factory is set and value.type.kind == "f"
  ):
    raise el.error(UnsupportedError, "defaultdict buckets require homogeneous scalar values and integer set elements")
  schema = ("bytes" if is_bytes else isinstance(key, tuple)), tuple(k.type.strong for k in words), value.type.strong
  if groups.schema is None:
    el.state.hints[groups.origin] = schema
    el.restart("infer defaultdict entry types")
  if schema != groups.schema:
    raise el.error(TypeInferenceError, "defaultdict entries must have uniform key and value types")
  if is_bytes:
    words = (groups.bytes.intern(el, key, True),)
  groups.write_conditions.update(
    node for node in el.node_stack if isinstance(node, (ast.If, ast.IfExp)) and node not in groups.outer_conditions
  )
  groups.writes.update(ctx for f in el.frames for ctx in f.loops if ctx not in groups.created_loops)
  for col, k in zip(groups.key_columns, words, strict=True):
    el.vec_append(col, k)
  el.vec_append(groups.values, value)


def _hash(words):
  h = np.uint64(14695981039346656037)
  for word in words:
    h = (h ^ np.uint64(word)) * np.uint64(1099511628211)
  return h ^ (h >> np.uint64(32))


def _index(columns):
  n = len(columns[0])
  cap = 2
  while cap < 2 * n:
    cap *= 2
  slots = np.zeros(cap, dtype=np.int64)
  for row in range(n):
    h = np.uint64(14695981039346656037)
    for col in columns:
      h = (h ^ np.uint64(col[row])) * np.uint64(1099511628211)
    pos = np.int64((h ^ (h >> np.uint64(32))) & np.uint64(cap - 1))
    while slots[pos] != 0:
      pos = (pos + 1) & (cap - 1)
    slots[pos] = row + 1
  return slots


def _find(columns, slots, words):
  mask = len(slots) - 1
  i = np.int64(_hash(words) & np.uint64(mask))
  while slots[i] != 0:
    row = slots[i] - 1
    match = True
    for col, word in zip(columns, words):
      match = match and col[row] == word
    if match:
      return row
    i = (i + 1) & mask
  return -1


def _bit_width_u64(x):
  w = 0
  v = x
  while v > np.uint64(0):
    v = v >> np.uint64(1)
    w = w + 1
  return w


def _set_order_single(ku, vu, kcol, vcol):
  n = len(ku)
  if n == 0:
    return np.empty(0, dtype=np.int64)
  ku_min = np.min(ku)
  ku_max = np.max(ku)
  vu_min = np.min(vu)
  vu_max = np.max(vu)
  k_bits = _bit_width_u64(ku_max - ku_min)
  v_bits = _bit_width_u64(vu_max - vu_min)
  if v_bits < 64 and (k_bits + v_bits) <= 64:
    v_shift = np.uint64(v_bits)
    comp = ((ku - ku_min) << v_shift) | (vu - vu_min)
    return np.argsort(comp, kind="mergesort")
  order0 = np.argsort(vcol, kind="mergesort")
  return order0[np.argsort(kcol[order0], kind="mergesort")]


def _ordered_u64_arr(el, arr):
  if arr.elt.kind == "i":
    return el.delayed(
      UInt64,
      arr.shape,
      lambda ix: ops.prim("bitxor", (ops.cast(ops.cast(el.elem(arr, ix), I), UInt64), _SIGN_BIT_U64), UInt64),
    )
  return el.delayed(UInt64, arr.shape, lambda ix: ops.cast(el.elem(arr, ix), UInt64))


def _layout(el, g, perm_block, perm_scope, perm_par_depth):
  from ..lib import numpy_lib as npimpl
  from ..lib.index_lib import _argsort_1d

  if g.schema is None:
    # An unused/unpopulated mapping has zero numeric rows.
    empty = el.alloc_array(I, (ZERO,), label="empty_groups")
    return Entries(
      (empty,),
      el.alloc_array(I, (ONE,), zero=True),
      empty,
      empty,
      el.alloc_array(I, (ir.Const(2, I),), zero=True),
      False,
    )
  keys = tuple(el.vec_to_array(v) for v in g.key_columns)
  vals = el.vec_to_array(g.values)

  def reorder(order, col):
    if order is None:
      return _argsort_1d(el, col)
    return el.as_concrete(el.getitem(order, _argsort_1d(el, el.as_concrete(el.getitem(col, order)))))

  def starts_for(ordered_cols):
    def boundary(ix):
      prev = (ops.imax(ops.isub(ix[0], ONE), ZERO),)
      fresh = ops.cmp("eq", ix[0], ZERO)
      for col in ordered_cols:
        fresh = ops.lor(fresh, ops.prim("ne", (el.elem(col, ix), el.elem(col, prev)), ops.Bool))
      return fresh

    return el.nonzero1d(el.delayed(ops.Bool, ordered_cols[0].shape, boundary))

  if g.factory is set:
    if len(keys) == 1:
      ku = _ordered_u64_arr(el, keys[0])
      vu = _ordered_u64_arr(el, vals)
      order = local_sets._call(el, _set_order_single, ku, vu, keys[0], vals)
    else:
      order = _argsort_1d(el, vals)
      for col in reversed(keys):
        order = reorder(order, col)
    allcols = tuple(el.as_concrete(el.getitem(col, order)) for col in (*keys, vals))

    def different(ix):
      prev = (ops.imax(ops.isub(ix[0], ONE), ZERO),)
      result = ops.cmp("eq", ix[0], ZERO)
      for col in allcols:
        result = ops.lor(result, ops.prim("ne", (el.elem(col, ix), el.elem(col, prev)), ops.Bool))
      return result

    keep = el.nonzero1d(el.delayed(ops.Bool, order.shape, different))
    ordered = tuple(el.as_concrete(el.getitem(col, keep)) for col in allcols[:-1])
    values = el.as_concrete(el.getitem(allcols[-1], keep))
    starts = starts_for(ordered)
    unique = tuple(el.as_concrete(el.getitem(col, starts)) for col in ordered)
    end = el.alloc_array(I, (ONE,), label="postings_end")
    el.emit(ir.Store(end.buf, ZERO, values.shape[0]))
    offsets = npimpl.concatenate(el, (starts, end))
    perm_mode = "set_min"
    perm_order = order
    perm_keep = keep
    perm_starts = None
  else:
    order = None
    for col in reversed(keys):
      order = reorder(order, col)
    ordered = tuple(el.as_concrete(el.getitem(col, order)) for col in keys)
    starts = starts_for(ordered)
    unique = tuple(el.as_concrete(el.getitem(col, starts)) for col in ordered)
    end = el.alloc_array(I, (ONE,), label="postings_end")
    el.emit(ir.Store(end.buf, ZERO, order.shape[0]))
    offsets = npimpl.concatenate(el, (starts, end))
    values = el.as_concrete(el.getitem(vals, order))
    if g.factory in (int, float):
      from ..lib.ragged_lib import segmented_reduce
      from ..ragged import RaggedArray

      values = el.call(segmented_reduce, ["add", RaggedArray(values, offsets)], {})
      offsets = None
    perm_mode = "starts"
    perm_order = order
    perm_keep = None
    perm_starts = starts
  slots = local_sets._call(el, _index, unique)
  perm_offsets = offsets

  def _build_perm(cur_el):
    from ..lib.index_lib import _argsort_1d as _argsort
    from ..lib.ragged_lib import segmented_reduce as _seg_reduce
    from ..ragged import RaggedArray as _Ragged

    def _emit_perm():
      if perm_mode == "starts":
        first_seen = cur_el.as_concrete(cur_el.getitem(perm_order, perm_starts))
      else:
        ord_d = cur_el.as_concrete(cur_el.getitem(perm_order, perm_keep))
        first_seen = cur_el.call(_seg_reduce, ["min", _Ragged(ord_d, perm_offsets)], {})
      return _argsort(cur_el, first_seen)

    if perm_block is cur_el.block or id(perm_block) in cur_el._enclosing_blocks:
      saved_par = cur_el.par_depth
      cur_el.par_depth = perm_par_depth
      try:
        with cur_el.in_block(perm_block, perm_scope):
          entries.permutation = _emit_perm()
      finally:
        cur_el.par_depth = saved_par
      return entries.permutation
    return _emit_perm()

  entries = Entries(unique, offsets, values, None, slots, g.schema[0], perm_builder=_build_perm)
  return entries


def freeze(el, g):
  loops = [ctx for frame in el.frames for ctx in frame.loops if ctx not in g.created_loops]
  if any(ctx in g.writes for ctx in loops):
    raise el.error(UnsupportedError, "defaultdict must finish building before reading in the same loop")
  if g.first_read is None:
    loc = el.loc()
    g.first_read = loc.lineno if loc else 0
  # Hoist a read-only index out of repeated lookups. Cache only within
  # the same control-flow block so conditional work cannot escape its branch.
  if not g.write_conditions.intersection(el.node_stack):
    block, scope, perm_par_depth = g.block, g.scope, g.parallel_depth
  else:
    block, scope = (loops[0].pre_block, loops[0].home) if loops else (el.block, el.scope)
    perm_par_depth = el.par_depth
  for b, entries in g.snapshots:
    if block is b:
      return entries
  saved_par = el.par_depth
  el.par_depth = perm_par_depth
  try:
    with el.in_block(block, scope):
      entries = _layout(el, g, block, scope, perm_par_depth)
      if entries.offsets is not None:
        el.frozen_posting_roots.update(el.get_roots(entries.values) or ())
      if g.bytes is not None:
        entries.byte_arena = el.vec_to_array(g.bytes.arena)
        entries.byte_offsets = el.vec_to_array(g.bytes.ends)
  finally:
    el.par_depth = saved_par
  g.snapshots.append((block, entries))
  return entries


def lookup(el, g, key):
  entries = freeze(el, g)
  words = key if isinstance(key, tuple) else (key,)
  mode = "bytes" if byte_keys.is_bytes(key) else isinstance(key, tuple)
  if mode == "bytes" and g.bytes is not None:
    words = (g.bytes.intern(el, key, False),)
  if g.schema is not None and (mode != g.schema[0] or len(words) != len(entries.keys)):
    raise el.error(TypeInferenceError, "defaultdict lookup key has the wrong shape")
  if not words or any(not isinstance(k, ir.Expr) or k.type.kind not in "iub" for k in words):
    raise el.error(TypeInferenceError, "defaultdict lookup needs integer keys")
  if g.schema is None:
    return entries, ir.Const(-1, I)
  return entries, local_sets._call(el, _find, entries.keys, entries.slots, words)


def _get(offsets, values, row, default):
  if row < 0:
    return default
  return values[offsets[row] : offsets[row + 1]]


def _get_scalar(values, row, default):
  if row < 0:
    return default
  return values[row]
