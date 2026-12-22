"""Staging of local integer sets. Reads choose a sorted snapshot or a live hash index."""

import numpy as np

from ..errors import TypeInferenceError, UnsupportedError
from ..ndtypes import UInt64
from ..syntax import ir, ops
from ..syntax.ops import ONE, ZERO, I
from ..syntax.values import ArrayVal, VecVal
from . import byte_keys


class SortedRows:
  def __init__(self, columns, tuple_keys):
    self.columns = columns
    self.tuple_keys = tuple_keys

  def at(self, el, index):
    parts = tuple(el.getitem(col, index) for col in self.columns)
    if isinstance(index, slice):
      return SortedRows(parts, self.tuple_keys)
    return parts if self.tuple_keys else parts[0]


class LocalSet:
  def __init__(self, origin, schema, columns, table, parallel_depth):
    self.origin = origin
    self.schema = schema
    self.columns = columns
    self.table = table
    self.parallel_depth = parallel_depth
    self.iterating = False


def _call(el, fn, *args):
  return el.call(el.lift(fn), list(args), {})


def _new_table(el, arity):
  # Two counters, followed by interleaved state and unsigned key words.
  n = 2 + 8 * (arity + 1)
  buf = ir.Var("set_data", ir.BufType(UInt64))
  slot = ir.Var("set_owner", ir.BufType(UInt64))
  length = ir.Var("set_words", I)
  el.mutables.update((buf.uid, slot.uid, length.uid))
  el.scope.owned.append(slot)
  el.emit(ir.Alloc(buf, ir.Const(n, I), zero=True))
  el.emit(ir.Assign(slot, buf))
  el.emit(ir.Assign(length, ir.Const(n, I)))
  return VecVal(buf, length, length, UInt64, slot, el.scope)


def new(el, node):
  origin = (el.frame.path, id(node))
  schema = el.hint_get((*origin, "set_schema"))
  live = el.hint_get((*origin, "set_live"))
  cols = tuple(el._alloc_vec(t, []) for t in schema[1]) if schema and not live else ()
  result = LocalSet(origin, schema, cols, _new_table(el, len(schema[1])) if schema and live else None, el.par_depth)
  result.bytes = byte_keys.BytePool(el) if schema and schema[0] == "bytes" else None
  return result


def _key(el, s, item, insert):
  if byte_keys.is_bytes(item):
    schema = ("bytes", (I,))
    if s.schema is None:
      el.state.hints[(*s.origin, "set_schema")] = schema
      el.restart("infer local byte-slice set")
    if s.schema != schema:
      raise el.error(TypeInferenceError, "set elements must have a single uniform key type")
    return (s.bytes.intern(el, item, insert),)
  keys = item if isinstance(item, tuple) else (item,)
  if not keys or any(not isinstance(x, ir.Expr) or x.type.kind not in "biu" for x in keys):
    raise el.error(UnsupportedError, "compiled set keys require integers or fixed tuples of integers")
  schema = (isinstance(item, tuple), tuple(x.type.strong for x in keys))
  if s.schema is None:
    el.state.hints[(*s.origin, "set_schema")] = schema
    el.restart("infer local set key type")
  if schema != s.schema:
    raise el.error(TypeInferenceError, "set elements must have a single uniform key type")
  return keys


def _request_hash(el, s):
  if not el.hint_get((*s.origin, "set_live")):
    el.state.hints[(*s.origin, "set_live")] = True
    el.restart("use a live local set index")


# These routines are ordinary numerical Python, inlined into the owning loop.
def _probe(data, words):
  stride = len(words) + 1
  mask = (len(data) - 2) // stride - 1
  h = np.uint64(14695981039346656037)
  for word in words:
    h = (h ^ np.uint64(word)) * np.uint64(1099511628211)
  slot = np.int64((h ^ (h >> np.uint64(32))) & np.uint64(mask))
  first = -1
  while True:
    pos = 2 + slot * stride
    state = data[pos]
    if state == 0:
      return first if first >= 0 else pos
    if state == 1:
      equal = True
      for i, word in enumerate(words):
        equal = equal and data[pos + 1 + i] == np.uint64(word)
      if equal:
        return pos
    elif first < 0:
      first = pos
    slot = (slot + 1) & mask


def _insert(data, words):
  p = _probe(data, words)
  if data[p] != 1:
    if data[p] == 0:
      data[1] += np.uint64(1)
    data[0] += np.uint64(1)
    data[p] = np.uint64(1)
    for i, v in enumerate(words):
      data[p + 1 + i] = np.uint64(v)


def _remove(data, words):
  p = _probe(data, words)
  if data[p] == 1:
    data[p] = np.uint64(2)
    data[0] -= np.uint64(1)


def _present(data, words):
  return data[_probe(data, words)] == 1


def _grow(el, s):
  v = s.table
  arity = len(s.schema[1])
  stride = ir.Const(arity + 1, I)
  old = el.vec_to_array(v)
  n = el.tmp(ops.iadd(ops.imul(ops.isub(v.length, ir.Const(2, I)), ir.Const(2, I)), ir.Const(2, I)), "set_words")
  buf = ir.Var("larger_set", ir.BufType(UInt64))
  el.emit(ir.Alloc(buf, n, zero=True))
  new = ArrayVal(UInt64, (n,), buf=buf, offset=ZERO, strides=(ONE,), contig=True)
  offset = ir.Var("set_entry", I)
  scope = ir.Scope("loop")
  body = []
  with el.in_block(body, scope, loop=True):
    insert = []
    with el.in_block(insert):
      key = tuple(ir.Load(old.buf, ops.iadd(offset, ir.Const(i + 1, I))) for i in range(arity))
      _call(el, _insert, new, key)
    el.emit(ir.If(ops.cmp("eq", ir.Load(old.buf, offset), ir.Const(1, UInt64)), insert, []))
    el.emit(ir.ReleaseScope(scope))
  el.emit(ir.ForRange(offset, ir.Const(2, I), v.length, stride, body, scope))
  el.emit(ir.Release(v.slot))
  el.emit(ir.Assign(v.slot, buf))
  el.emit(ir.Assign(v.buf, buf))
  el.emit(ir.Assign(v.length, n))


def mutate(el, s, method, item):
  if s.parallel_depth != el.par_depth:
    raise el.error(UnsupportedError, "concurrent mutation of one set is unsupported")
  if s.iterating:
    raise el.error(UnsupportedError, "mutating a set while iterating is unsupported")
  if method == "update":
    if isinstance(item, tuple):
      for v in item:
        mutate(el, s, "add", v)
      return
    n, getter = el.iter_source(item)
    idx = ir.Var("set_item", I)
    sc = ir.Scope("loop")
    body = []
    with el.in_block(body, sc, loop=True):
      mutate(el, s, "add", getter(idx))
      el.emit(ir.ReleaseScope(sc))
    el.emit(ir.ForRange(idx, ZERO, n, ONE, body, sc))
    return
  key = _key(el, s, item, method == "add")
  if method == "discard":
    _request_hash(el, s)
    _call(el, _remove, el.vec_to_array(s.table), key)
    return
  if s.table is None:
    for col, word in zip(s.columns, key, strict=True):
      el.vec_append(col, word)
    return
  grow = []
  with el.in_block(grow):
    _grow(el, s)
  used = ops.cast(ir.Load(s.table.buf, ONE), I)
  el.emit(
    ir.If(
      ops.cmp("ge", ops.imul(used, ir.Const(2 * (len(key) + 1), I)), ops.isub(s.table.length, ir.Const(2, I))), grow, []
    )
  )
  _call(el, _insert, el.vec_to_array(s.table), key)


def contains(el, s, key):
  words = _key(el, s, key, False)
  _request_hash(el, s)
  return _call(el, _present, el.vec_to_array(s.table), words)


def rows(el, s, reverse=False):
  from ..lib import numpy_lib
  from ..lib.index_lib import _argsort_1d

  if not s.schema:
    return (el.alloc_array(I, (ZERO,), label="empty_set"),)
  if s.table is None:
    cols = tuple(el.vec_to_array(v) for v in s.columns)
  else:
    stride = ir.Const(len(s.schema[1]) + 1, I)
    raw = el.vec_to_array(s.table)
    states = el.getitem(raw, slice(ir.Const(2, I), None, stride))
    keep = el.nonzero1d(
      el.delayed(ops.Bool, states.shape, lambda ix: ops.cmp("eq", el.elem(states, ix), ir.Const(1, UInt64)))
    )
    cols = tuple(
      el.as_concrete(
        el.delayed(
          t,
          keep.shape,
          lambda ix, j=i, dt=t: ops.cast(
            el.elem(raw, (ops.iadd(ops.imul(el.elem(keep, ix), stride), ir.Const(3 + j, I)),)), dt
          ),
        )
      )
      for i, t in enumerate(s.schema[1])
    )
  order = None
  for col in reversed(cols):
    if order is None:
      order = _argsort_1d(el, col)
    else:
      order = el.as_concrete(el.getitem(order, _argsort_1d(el, el.as_concrete(el.getitem(col, order)))))
  cols = tuple(el.as_concrete(el.getitem(col, order)) for col in cols)
  if s.table is None:

    def boundary(ix):
      i = ix[0]
      prev = ops.imax(ops.isub(i, ONE), ZERO)
      new = ops.cmp("eq", i, ZERO)
      for col in cols:
        new = ops.lor(new, ops.cmp("ne", el.elem(col, ix), el.elem(col, (prev,))))
      return new

    keep = el.nonzero1d(el.delayed(ops.Bool, order.shape, boundary))
    cols = tuple(el.as_concrete(el.getitem(col, keep)) for col in cols)
  return tuple(numpy_lib.flip(el, col, 0) for col in cols) if reverse else cols


def length(el, s):
  if s.table is not None:
    return el.tmp(ops.cast(ir.Load(s.table.buf, ZERO), I), "set_size")
  return rows(el, s)[0].shape[0]


def sorted_rows(el, s, reverse=False):
  if s.bytes is not None:
    return s.bytes.sorted_rows(el, rows(el, s)[0], reverse)
  return SortedRows(rows(el, s, reverse), bool(s.schema and s.schema[0]))
