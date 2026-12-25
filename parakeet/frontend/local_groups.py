"""Build local posting lists and freeze them into an insertion-ordered key index and CSR."""

import ast

import numpy as np

from ..errors import TypeInferenceError, UnsupportedError
from ..lib.adverbs import parfor, scatter_reduce
from ..ndtypes import UInt64
from ..prims import ctz, popcount
from ..syntax import ir, ops
from ..syntax.ops import ONE, ZERO, I
from . import byte_keys, local_sets

_SIGN_BIT_U64 = ir.Const(1 << 63, UInt64)
_DIRECT_MAX_SPAN = 262144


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
  def __init__(
    self,
    keys,
    offsets,
    values,
    permutation,
    slots,
    tuple_keys,
    *,
    perm_builder=None,
    direct_map=None,
    direct_min=None,
    direct_span=None,
    direct_signed=False,
  ):
    self.keys, self.offsets, self.values, self.permutation, self.slots = keys, offsets, values, permutation, slots
    self.tuple_keys = tuple_keys
    self._perm_builder = perm_builder
    self.direct_map = direct_map
    self.direct_min = direct_min
    self.direct_span = direct_span
    self.direct_signed = direct_signed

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


def _find_single_signed(col, slots, direct_map, direct_min, direct_span, word):
  if direct_span > 0:
    u = np.uint64(np.int64(word)) ^ np.uint64(1 << 63)
    if u >= direct_min:
      diff = u - direct_min
      if diff < np.uint64(direct_span):
        return direct_map[np.int64(diff)]
    return -1
  return _find((col,), slots, (word,))


def _find_single_unsigned(col, slots, direct_map, direct_min, direct_span, word):
  if direct_span > 0:
    u = np.uint64(word)
    if u >= direct_min:
      diff = u - direct_min
      if diff < np.uint64(direct_span):
        return direct_map[np.int64(diff)]
    return -1
  return _find((col,), slots, (word,))


def _build_direct_or_hash_single(unique_u, unique_k):
  nu = len(unique_k)
  if nu == 0:
    return np.empty(0, dtype=np.int64), np.uint64(0), np.int64(0), np.zeros(2, dtype=np.int64)
  ku_min = np.min(unique_u)
  ku_max = np.max(unique_u)
  k_diff = ku_max - ku_min
  limit = 4 * nu if 4 * nu > 65536 else 65536
  if k_diff < np.uint64(262144) and (np.int64(k_diff) + 1) <= limit:
    k_span = np.int64(k_diff) + 1
    dmap = np.full(k_span, -1, dtype=np.int64)

    def _fill_dmap(r):
      dmap[np.int64(unique_u[r] - ku_min)] = r

    parfor(_fill_dmap, nu)
    return dmap, ku_min, k_span, np.empty(0, dtype=np.int64)
  return np.empty(0, dtype=np.int64), np.uint64(0), np.int64(0), _index((unique_k,))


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


def _build_set_single(ku, vu, kcol, vcol, k_signed, v_signed):
  n = len(ku)
  if n == 0:
    empty_k = np.empty(0, dtype=kcol.dtype)
    empty_v = np.empty(0, dtype=vcol.dtype)
    empty_i = np.empty(0, dtype=np.int64)
    return (
      empty_k,
      np.zeros(1, dtype=np.int64),
      empty_v,
      empty_i,
      np.uint64(0),
      np.int64(0),
      np.zeros(2, dtype=np.int64),
      False,
      empty_i,
      empty_i,
    )
  ku_min = np.min(ku)
  ku_max = np.max(ku)
  vu_min = np.min(vu)
  vu_max = np.max(vu)
  k_diff = ku_max - ku_min
  v_diff = vu_max - vu_min
  k_limit = n if n > 65536 else 65536
  if k_diff < np.uint64(262144) and v_diff < np.uint64(64) and (np.int64(k_diff) + 1) <= k_limit:
    k_span = np.int64(k_diff) + 1
    k_offs = (ku - ku_min).astype(np.int64)
    v_bits_arr = np.uint64(1) << (vu - vu_min)
    masks = scatter_reduce(k_span, k_offs, v_bits_arr, op="bitor", init=np.uint64(0))
    nonempty = np.nonzero(masks != np.uint64(0))[0]
    nu = len(nonempty)
    u_masks = masks[nonempty]
    u_counts = popcount(u_masks).astype(np.int64)
    offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(u_counts)))
    total_vals = offsets[nu]
    unique_k = np.empty(nu, dtype=kcol.dtype)
    values = np.empty(total_vals, dtype=vcol.dtype)
    dmap = np.full(k_span, -1, dtype=np.int64)
    sign_bit = np.uint64(1 << 63)

    def _unpack_bucket(r):
      k_off = nonempty[r]
      dmap[k_off] = r
      ku_val = ku_min + np.uint64(k_off)
      if k_signed:
        unique_k[r] = np.int64(ku_val ^ sign_bit)
      else:
        unique_k[r] = ku_val
      m = u_masks[r]
      pos = offsets[r]
      while m != np.uint64(0):
        b = np.uint64(ctz(m))
        vu_val = vu_min + b
        if v_signed:
          values[pos] = np.int64(vu_val ^ sign_bit)
        else:
          values[pos] = vu_val
        pos = pos + 1
        m = m & (m - np.uint64(1))

    parfor(_unpack_bucket, nu)
    return (
      unique_k,
      offsets,
      values,
      dmap,
      ku_min,
      k_span,
      np.empty(0, dtype=np.int64),
      True,
      nonempty,
      np.empty(0, dtype=np.int64),
    )

  # General fallback: composite uint64 radix sort (or 2-pass sort on bit-width overflow)
  k_bits = _bit_width_u64(k_diff)
  v_bits = _bit_width_u64(v_diff)
  if v_bits < 64 and (k_bits + v_bits) <= 64:
    v_shift = np.uint64(v_bits)
    comp = ((ku - ku_min) << v_shift) | (vu - vu_min)
    order = np.argsort(comp, kind="mergesort")
  else:
    order0 = np.argsort(vcol, kind="mergesort")
    order = order0[np.argsort(kcol[order0], kind="mergesort")]
  s_k = kcol[order]
  s_v = vcol[order]
  prev_i = np.maximum(np.arange(n, dtype=np.int64) - 1, 0)
  diff_kv = (np.arange(n, dtype=np.int64) == 0) | (s_k != s_k[prev_i]) | (s_v != s_v[prev_i])
  keep = np.nonzero(diff_kv)[0]
  ord_k = s_k[keep]
  values = s_v[keep]
  nk = len(keep)
  prev_k = np.maximum(np.arange(nk, dtype=np.int64) - 1, 0)
  diff_k = (np.arange(nk, dtype=np.int64) == 0) | (ord_k != ord_k[prev_k])
  starts = np.nonzero(diff_k)[0]
  unique_k = ord_k[starts]
  end_arr = np.empty(1, dtype=np.int64)
  end_arr[0] = nk
  offsets = np.concatenate((starts, end_arr))
  nu = len(unique_k)
  d_limit = 4 * nu if 4 * nu > 65536 else 65536
  if nu > 0 and k_diff < np.uint64(262144) and (np.int64(k_diff) + 1) <= d_limit:
    k_span = np.int64(k_diff) + 1
    dmap = np.full(k_span, -1, dtype=np.int64)
    sign_bit = np.uint64(1 << 63)

    def _fill_dmap_fb(r):
      uk = unique_k[r]
      uu = (np.uint64(np.int64(uk)) ^ sign_bit) if k_signed else np.uint64(uk)
      dmap[np.int64(uu - ku_min)] = r

    parfor(_fill_dmap_fb, nu)
    slots = np.empty(0, dtype=np.int64)
    d_min = ku_min
    d_span = k_span
  else:
    dmap = np.empty(0, dtype=np.int64)
    d_min = np.uint64(0)
    d_span = np.int64(0)
    slots = _index((unique_k,))
  return unique_k, offsets, values, dmap, d_min, d_span, slots, False, order, keep


def _bitmask_perm(ku, ku_min, nonempty, k_span):
  n = len(ku)
  if len(nonempty) == 0:
    return np.empty(0, dtype=np.int64)
  k_offs = (ku - ku_min).astype(np.int64)
  first_at_off = scatter_reduce(k_span, k_offs, np.arange(n, dtype=np.int64), op="min", init=n)
  first_seen = first_at_off[nonempty]
  return np.argsort(first_seen, kind="mergesort")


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

  direct_map = None
  direct_min = None
  direct_span = None
  direct_signed = False
  perm_used_bitmask = None
  perm_aux1 = None
  perm_aux2 = None

  if g.factory is set and len(keys) == 1 and g.schema[0] != "bytes":
    ku = _ordered_u64_arr(el, keys[0])
    vu = _ordered_u64_arr(el, vals)
    k_signed = keys[0].elt.kind == "i"
    v_signed = vals.elt.kind == "i"
    (
      unique_k,
      offsets,
      values,
      direct_map,
      direct_min,
      direct_span,
      slots,
      perm_used_bitmask,
      perm_aux1,
      perm_aux2,
    ) = local_sets._call(el, _build_set_single, ku, vu, keys[0], vals, el.lift(k_signed), el.lift(v_signed))
    unique = (unique_k,)
    direct_signed = k_signed
    perm_mode = "set_single"
    perm_order = None
    perm_keep = None
    perm_starts = None
  elif g.factory is set:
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
    slots = local_sets._call(el, _index, unique)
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
    if len(keys) == 1 and g.schema[0] != "bytes":
      ku_u = _ordered_u64_arr(el, unique[0])
      direct_map, direct_min, direct_span, slots = local_sets._call(el, _build_direct_or_hash_single, ku_u, unique[0])
      direct_signed = keys[0].elt.kind == "i"
    else:
      slots = local_sets._call(el, _index, unique)
    perm_mode = "starts"
    perm_order = order
    perm_keep = None
    perm_starts = starts
  perm_offsets = offsets

  def _build_perm(cur_el):
    from ..lib.index_lib import _argsort_1d as _argsort
    from ..lib.ragged_lib import segmented_reduce as _seg_reduce
    from ..ragged import RaggedArray as _Ragged

    def _emit_perm():
      if perm_mode == "starts":
        first_seen = cur_el.as_concrete(cur_el.getitem(perm_order, perm_starts))
        return _argsort(cur_el, first_seen)
      if perm_mode == "set_single":

        def _perm_single(used_bm, aux1, aux2, ku_arr, d_min, d_span, p_offs):
          if used_bm:
            return _bitmask_perm(ku_arr, d_min, aux1, d_span)
          ord_d = aux1[aux2]
          fs = _seg_reduce("min", _Ragged(ord_d, p_offs))
          return np.argsort(fs, kind="mergesort")

        return local_sets._call(
          cur_el, _perm_single, perm_used_bitmask, perm_aux1, perm_aux2, ku, direct_min, direct_span, perm_offsets
        )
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

  entries = Entries(
    unique,
    offsets,
    values,
    None,
    slots,
    g.schema[0],
    perm_builder=_build_perm,
    direct_map=direct_map,
    direct_min=direct_min,
    direct_span=direct_span,
    direct_signed=direct_signed,
  )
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
  if entries.direct_map is not None and len(words) == 1:
    finder = _find_single_signed if entries.direct_signed else _find_single_unsigned
    return entries, local_sets._call(
      el, finder, entries.keys[0], entries.slots, entries.direct_map, entries.direct_min, entries.direct_span, words[0]
    )
  return entries, local_sets._call(el, _find, entries.keys, entries.slots, words)


def _get(offsets, values, row, default):
  if row < 0:
    return default
  return values[offsets[row] : offsets[row + 1]]


def _get_scalar(values, row, default):
  if row < 0:
    return default
  return values[row]
