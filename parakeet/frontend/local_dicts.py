"""Staging of mutable local runtime dictionaries (open-addressing hash table)."""

from __future__ import annotations

import numpy as np

from ..errors import StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Float64, ScalarType, UInt64, join
from ..syntax import ir, ops
from ..syntax.ops import ONE, ZERO, I, cast, cmp, iadd, imul, isub
from ..syntax.values import ArrayVal, VecVal, ZipVal
from . import byte_keys, local_sets

_MISSING = object()


class LocalDict:
  """Mutable runtime local dict backed by a growable open-addressing key table and parallel value buffer."""

  def __init__(self, origin, schema, table: VecVal, vals: VecVal, parallel_depth: int, bytes_pool=None):
    self.origin = origin
    self.schema = schema  # (key_mode, key_types, val_type)
    self.table = table
    self.vals = vals
    self.parallel_depth = parallel_depth
    self.bytes = bytes_pool
    self.iterating = False


def _call(el, fn, *args):
  return el.call(el.lift(fn), list(args), {})


def _new_table(el, arity: int, cap: int = 8) -> VecVal:
  # table[0] = live count, table[1] = occupied + tombstones, followed by cap * (arity + 1) slots.
  n = 2 + cap * (arity + 1)
  buf = ir.Var("dict_keys", ir.BufType(UInt64))
  slot = ir.Var("dict_kowner", ir.BufType(UInt64))
  length = ir.Var("dict_kwords", I)
  el.mutables.update((buf.uid, slot.uid, length.uid))
  el.scope.owned.append(slot)
  el.emit(ir.Alloc(buf, ir.Const(n, I), zero=True))
  el.emit(ir.Assign(slot, buf))
  el.emit(ir.Assign(length, ir.Const(n, I)))
  return VecVal(buf, length, length, UInt64, slot, el.scope)


def _new_vals(el, val_type: ScalarType, cap: int = 8) -> VecVal:
  val_type = val_type.strong
  buf = ir.Var("dict_vals", ir.BufType(val_type))
  slot = ir.Var("dict_vowner", ir.BufType(val_type))
  length = ir.Var("dict_vcap", I)
  el.mutables.update((buf.uid, slot.uid, length.uid))
  el.scope.owned.append(slot)
  el.emit(ir.Alloc(buf, ir.Const(cap, I), zero=True))
  el.emit(ir.Assign(slot, buf))
  el.emit(ir.Assign(length, ir.Const(cap, I)))
  return VecVal(buf, length, length, val_type, slot, el.scope)


def key_schema_of(el, item):
  """Return ``(key_mode, key_types)`` for a runtime dict key, or raise if unsupported."""
  if byte_keys.is_bytes(item):
    return ("bytes", (I,))
  keys = item if isinstance(item, tuple) else (item,)
  if not keys or any(not isinstance(x, ir.Expr) or x.type.kind not in "biu" for x in keys):
    raise el.error(
      UnsupportedError,
      "compiled runtime dict keys require integers, fixed tuples of integers, or byte slices",
    )
  return (isinstance(item, tuple), tuple(x.type.strong for x in keys))


def val_type_of(el, value) -> ScalarType:
  sv = el.as_scalar(value, "dict value")
  if sv.type.kind not in "biuf":
    raise el.error(UnsupportedError, f"compiled runtime dict values require scalar types, got {sv.type.name}")
  return sv.type.strong


def new(el, origin, schema=None) -> LocalDict:
  if schema is None:
    schema = el.hint_get((*origin, "dict_schema"))
  assert schema is not None
  key_mode, key_types, val_type = schema
  table = _new_table(el, len(key_types))
  vals = _new_vals(el, val_type)
  bpool = byte_keys.BytePool(el) if key_mode == "bytes" else None
  return LocalDict(origin, schema, table, vals, el.par_depth, bpool)


def promote_from_static(el, d: dict, key, value=_MISSING, *, default=_MISSING) -> None:
  """Record a runtime dict schema hint for empty local dict ``d`` and restart elaboration."""
  origin = el._dict_origins.get(id(d))
  if origin is None:
    raise el.error(
      StaticValueError,
      "dictionary lookup requires a known string key",
    )
  key_mode, key_types = key_schema_of(el, key)
  if value is not _MISSING:
    vt = val_type_of(el, value)
  elif default is not _MISSING and default is not None:
    vt = val_type_of(el, default)
  else:
    vt = Float64
  hint_key = (*origin, "dict_schema")
  prev = el.hint_get(hint_key)
  if prev is not None:
    prev_mode, prev_kt, prev_vt = prev
    if prev_mode != key_mode or len(prev_kt) != len(key_types):
      raise el.error(TypeInferenceError, "runtime dict keys must have a single uniform key structure")
    key_types = tuple(join(a, b).strong for a, b in zip(prev_kt, key_types))
    vt = join(prev_vt, vt).strong
  el.state.hints[hint_key] = (key_mode, key_types, vt)
  el.restart("promote local dict")


def _extract_key(el, d: LocalDict, item, *, insert: bool) -> tuple[ir.Expr, ...]:
  key_mode, key_types, val_type = d.schema
  if key_mode == "bytes":
    if not byte_keys.is_bytes(item):
      raise el.error(TypeInferenceError, "runtime dict keys must all be byte slices")
    return (d.bytes.intern(el, item, insert),)
  is_tup = isinstance(item, tuple)
  if is_tup != bool(key_mode):
    raise el.error(TypeInferenceError, "runtime dict keys must have a single uniform key structure")
  keys = item if is_tup else (item,)
  if len(keys) != len(key_types) or any(not isinstance(x, ir.Expr) or x.type.kind not in "biu" for x in keys):
    raise el.error(TypeInferenceError, "runtime dict keys must have uniform integer types")
  joined = tuple(join(a, b.type).strong for a, b in zip(key_types, keys))
  if joined != key_types:
    el.state.hints[(*d.origin, "dict_schema")] = (key_mode, joined, val_type)
    el.restart("widen local dict key type")
  return tuple(cast(x, t) for x, t in zip(keys, key_types))


def _ensure_val_type(el, d: LocalDict, value) -> ir.Expr:
  sv = el.as_scalar(value, "dict value")
  key_mode, key_types, val_type = d.schema
  joined = join(val_type, sv.type).strong
  if joined != val_type:
    el.state.hints[(*d.origin, "dict_schema")] = (key_mode, key_types, joined)
    el.restart("widen local dict value type")
  return cast(sv, val_type)


# ---- Pure numerical Python routines inlined directly into Parakeet IR ------


def _set_entry(data, vals, words, value):
  p = local_sets._probe(data, words)
  stride = len(words) + 1
  slot = (p - 2) // stride
  if data[p] != 1:
    if data[p] == 0:
      data[1] += np.uint64(1)
    data[0] += np.uint64(1)
    data[p] = np.uint64(1)
    for i, w in enumerate(words):
      data[p + 1 + i] = np.uint64(w)
  vals[slot] = value


def _probe_slot(data, words):
  p = local_sets._probe(data, words)
  stride = len(words) + 1
  slot = (p - 2) // stride
  return data[p] == 1, p, slot


def _grow(el, d: LocalDict) -> None:
  kv = d.table
  vv = d.vals
  arity = len(d.schema[1])
  val_type = d.schema[2]
  stride = ir.Const(arity + 1, I)
  old_k = el.vec_to_array(kv)
  old_v = el.vec_to_array(vv)
  old_cap = vv.length
  new_cap = el.tmp(imul(old_cap, ir.Const(2, I)), "dict_cap")
  new_words = el.tmp(iadd(imul(new_cap, stride), ir.Const(2, I)), "dict_kwords")
  kbuf = ir.Var("larger_dict_k", ir.BufType(UInt64))
  vbuf = ir.Var("larger_dict_v", ir.BufType(val_type))
  el.emit(ir.Alloc(kbuf, new_words, zero=True))
  el.emit(ir.Alloc(vbuf, new_cap, zero=True))
  new_k = ArrayVal(UInt64, (new_words,), buf=kbuf, offset=ZERO, strides=(ONE,), contig=True)
  new_v = ArrayVal(val_type, (new_cap,), buf=vbuf, offset=ZERO, strides=(ONE,), contig=True)
  s_idx = ir.Var("dict_slot", I)
  scope = ir.Scope("loop")
  body: list = []
  with el.in_block(body, scope, loop=True):
    off = el.tmp(iadd(ir.Const(2, I), imul(s_idx, stride)), "doff")
    insert: list = []
    with el.in_block(insert):
      key = tuple(ir.Load(old_k.buf, iadd(off, ir.Const(i + 1, I))) for i in range(arity))
      val = ir.Load(old_v.buf, s_idx)
      _call(el, _set_entry, new_k, new_v, key, val)
    el.emit(ir.If(cmp("eq", ir.Load(old_k.buf, off), ir.Const(1, UInt64)), insert, []))
    el.emit(ir.ReleaseScope(scope))
  el.emit(ir.ForRange(s_idx, ZERO, old_cap, ONE, body, scope))
  el.emit(ir.Release(kv.slot))
  el.emit(ir.Assign(kv.slot, kbuf))
  el.emit(ir.Assign(kv.buf, kbuf))
  el.emit(ir.Assign(kv.length, new_words))
  el.emit(ir.Release(vv.slot))
  el.emit(ir.Assign(vv.slot, vbuf))
  el.emit(ir.Assign(vv.buf, vbuf))
  el.emit(ir.Assign(vv.length, new_cap))


def setitem(el, d: LocalDict, key, value) -> None:
  if d.parallel_depth != el.par_depth:
    raise el.error(UnsupportedError, "concurrent mutation of one dict is unsupported")
  if d.iterating:
    raise el.error(UnsupportedError, "mutating a dict while iterating is unsupported")
  words = _extract_key(el, d, key, insert=True)
  val = _ensure_val_type(el, d, value)
  grow: list = []
  with el.in_block(grow):
    _grow(el, d)
  used = cast(ir.Load(d.table.buf, ONE), I)
  el.emit(ir.If(cmp("ge", imul(used, ir.Const(2, I)), d.vals.length), grow, []))
  _call(el, _set_entry, el.vec_to_array(d.table), el.vec_to_array(d.vals), words, val)


def getitem(el, d: LocalDict, key) -> ir.Expr:
  words = _extract_key(el, d, key, insert=False)
  found, _, slot = _call(el, _probe_slot, el.vec_to_array(d.table), words)
  if el.options.bounds_check:
    el.check(found, "KeyError", "key not found in dict")
  return el.tmp(ir.Load(d.vals.buf, slot), "dval")


def get(el, d: LocalDict, key, default=None) -> ir.Expr:
  words = _extract_key(el, d, key, insert=False)
  val_type = d.schema[2]
  if default is None:
    def_e = ir.Const(0.0 if val_type.kind == "f" else 0, val_type)
  else:
    def_e = el.as_scalar(default, "default")
  out_t = join(val_type, def_e.type).strong
  found, _, slot = _call(el, _probe_slot, el.vec_to_array(d.table), words)
  raw = cast(ir.Load(d.vals.buf, slot), out_t)
  return el.tmp(ops.select(found, raw, cast(def_e, out_t)), "dget")


def contains(el, d: LocalDict, key) -> ir.Expr:
  words = _extract_key(el, d, key, insert=False)
  return _call(el, local_sets._present, el.vec_to_array(d.table), words)


def pop(el, d: LocalDict, key, default=_MISSING) -> ir.Expr:
  if d.parallel_depth != el.par_depth:
    raise el.error(UnsupportedError, "concurrent mutation of one dict is unsupported")
  if d.iterating:
    raise el.error(UnsupportedError, "mutating a dict while iterating is unsupported")
  words = _extract_key(el, d, key, insert=False)
  val_type = d.schema[2]
  found, pos, slot = _call(el, _probe_slot, el.vec_to_array(d.table), words)
  if default is _MISSING:
    if el.options.bounds_check:
      el.check(found, "KeyError", "key not found in dict")
    res = el.tmp(ir.Load(d.vals.buf, slot), "dpop")
    rem: list = []
    with el.in_block(rem):
      el.emit(ir.Store(d.table.buf, pos, ir.Const(2, UInt64)))
      el.emit(ir.Store(d.table.buf, ZERO, isub(ir.Load(d.table.buf, ZERO), ir.Const(1, UInt64))))
    el.emit(ir.If(found, rem, []))
    return res
  def_e = el.as_scalar(default, "default")
  out_t = join(val_type, def_e.type).strong
  res = el.tmp(ops.select(found, cast(ir.Load(d.vals.buf, slot), out_t), cast(def_e, out_t)), "dpop")
  rem = []
  with el.in_block(rem):
    el.emit(ir.Store(d.table.buf, pos, ir.Const(2, UInt64)))
    el.emit(ir.Store(d.table.buf, ZERO, isub(ir.Load(d.table.buf, ZERO), ir.Const(1, UInt64))))
  el.emit(ir.If(found, rem, []))
  return res


def delete(el, d: LocalDict, key) -> None:
  pop(el, d, key)


def clear(el, d: LocalDict) -> None:
  if d.parallel_depth != el.par_depth:
    raise el.error(UnsupportedError, "concurrent mutation of one dict is unsupported")
  if d.iterating:
    raise el.error(UnsupportedError, "mutating a dict while iterating is unsupported")
  idx = ir.Var("dclr", I)
  scope = ir.Scope("loop")
  body = [ir.Store(d.table.buf, idx, ir.Const(0, UInt64)), ir.ReleaseScope(scope)]
  el.emit(ir.ForRange(idx, ZERO, d.table.length, ONE, body, scope))


def length(el, d: LocalDict) -> ir.Expr:
  return el.tmp(cast(ir.Load(d.table.buf, ZERO), I), "dict_len")


def _active_slots(el, d: LocalDict) -> ArrayVal:
  stride = ir.Const(len(d.schema[1]) + 1, I)
  raw = el.vec_to_array(d.table)
  states = el.getitem(raw, slice(ir.Const(2, I), None, stride))
  return el.nonzero1d(
    el.delayed(ops.Bool, states.shape, lambda ix: cmp("eq", el.elem(states, ix), ir.Const(1, UInt64)))
  )


def keys_view(el, d: LocalDict, *, keep: ArrayVal | None = None):
  if keep is None:
    keep = _active_slots(el, d)
  key_mode, key_types, _ = d.schema
  stride = ir.Const(len(key_types) + 1, I)
  raw = el.vec_to_array(d.table)
  cols = tuple(
    el.as_concrete(
      el.delayed(
        t,
        keep.shape,
        lambda ix, j=i, dt=t: cast(
          el.elem(raw, (iadd(imul(el.elem(keep, ix), stride), ir.Const(3 + j, I)),)),
          dt,
        ),
      )
    )
    for i, t in enumerate(key_types)
  )
  if key_mode == "bytes":
    return d.bytes.sorted_rows(el, cols[0], reverse=False)
  if key_mode:
    return local_sets.SortedRows(cols, True)
  return cols[0]


def values_view(el, d: LocalDict, *, keep: ArrayVal | None = None) -> ArrayVal:
  if keep is None:
    keep = _active_slots(el, d)
  raw_v = el.vec_to_array(d.vals)
  val_type = d.schema[2]
  return el.as_concrete(el.delayed(val_type, keep.shape, lambda ix: el.elem(raw_v, (el.elem(keep, ix),))))


def items_view(el, d: LocalDict) -> ZipVal:
  keep = _active_slots(el, d)
  return ZipVal((keys_view(el, d, keep=keep), values_view(el, d, keep=keep)), ops.FALSE)


def sorted_keys(el, d: LocalDict, reverse: bool = False):
  from ..lib import numpy_lib
  from ..lib.index_lib import _argsort_1d

  keep = _active_slots(el, d)
  key_mode, key_types, _ = d.schema
  stride = ir.Const(len(key_types) + 1, I)
  raw = el.vec_to_array(d.table)
  cols = tuple(
    el.as_concrete(
      el.delayed(
        t,
        keep.shape,
        lambda ix, j=i, dt=t: cast(
          el.elem(raw, (iadd(imul(el.elem(keep, ix), stride), ir.Const(3 + j, I)),)),
          dt,
        ),
      )
    )
    for i, t in enumerate(key_types)
  )
  if key_mode == "bytes":
    return d.bytes.sorted_rows(el, cols[0], reverse=reverse)
  order = None
  for col in reversed(cols):
    if order is None:
      order = _argsort_1d(el, col)
    else:
      order = el.as_concrete(el.getitem(order, _argsort_1d(el, el.as_concrete(el.getitem(col, order)))))
  cols = tuple(el.as_concrete(el.getitem(col, order)) for col in cols)
  if reverse:
    cols = tuple(numpy_lib.flip(el, col, 0) for col in cols)
  return local_sets.SortedRows(cols, bool(key_mode)) if key_mode else cols[0]
