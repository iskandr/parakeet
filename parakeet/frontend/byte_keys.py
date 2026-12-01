"""Snapshot variable-width keys into an intern table and compare collisions by byte content."""

import numpy as np

from ..ndtypes import UInt8, UInt64
from ..syntax import ir, ops
from ..syntax.ops import ONE, ZERO, I
from ..syntax.values import ArrayVal


def is_bytes(value):
  return isinstance(value, ArrayVal) and value.elt is UInt8 and value.rank == 1


def _hash(data):
  h = np.uint64(14695981039346656037)
  for i in range(len(data)):
    h = (h ^ np.uint64(data[i])) * np.uint64(1099511628211)
  return h


def _locate(slots, hashes, offsets, arena, key, h):
  mask = len(slots) - 1
  idx = np.int64(h & np.uint64(mask))
  while slots[idx] != 0:
    row = slots[idx] - 1
    start = offsets[row]
    if hashes[row] == h and offsets[row + 1] - start == len(key):
      equal = True
      for i in range(len(key)):
        if arena[start + i] != key[i]:
          equal = False
          break
      if equal:
        return idx
    idx = (idx + 1) & mask
  return idx


def _rehash(slots, hashes):
  mask = len(slots) - 1
  for row in range(len(hashes)):
    idx = np.int64(hashes[row] & np.uint64(mask))
    while slots[idx] != 0:
      idx = (idx + 1) & mask
    slots[idx] = row + 1


def _less(a, b, arena, offsets):
  x, y = offsets[a], offsets[b]
  nx, ny = offsets[a + 1] - x, offsets[b + 1] - y
  for j in range(min(nx, ny)):
    if arena[x + j] != arena[y + j]:
      return arena[x + j] < arena[y + j]
  return nx < ny


def _order(ids, arena, offsets):
  src = ids.copy()
  dst = np.empty_like(src)
  width = 1
  while width < len(src):
    for start in range(0, len(src), 2 * width):
      split = min(start + width, len(src))
      end = min(split + width, len(src))
      a, b = start, split
      for j in range(start, end):
        if a < split and (b >= end or _less(src[a], src[b], arena, offsets)):
          dst[j] = src[a]
          a += 1
        else:
          dst[j] = src[b]
          b += 1
    src, dst = dst, src
    width *= 2
  return src


class ByteRows:
  def __init__(self, ids, arena, offsets):
    self.ids, self.arena, self.offsets = ids, arena, offsets

  def at(self, el, i):
    if isinstance(i, slice):
      return ByteRows(el.getitem(self.ids, i), self.arena, self.offsets)
    row = el.getitem(self.ids, i)
    return el.getitem(self.arena, slice(el.elem(self.offsets, (row,)), el.elem(self.offsets, (ops.iadd(row, ONE),))))


class BytePool:
  def __init__(self, el):
    self.arena = el._alloc_vec(UInt8, [])
    self.ends = el._alloc_vec(I, [ZERO])
    self.hashes = el._alloc_vec(UInt64, [])
    self.slots = el._alloc_vec(I, [ZERO] * 8)

  def intern(self, el, key, insert):
    from .local_sets import _call

    t = self.slots
    if insert:
      grow = []
      with el.in_block(grow):
        n = el.tmp(ops.imul(t.length, ir.Const(2, I)), "byte_capacity")
        buf = ir.Var("byte_slots", ir.BufType(I))
        el.emit(ir.Alloc(buf, n, zero=True))
        new = ArrayVal(I, (n,), buf=buf, offset=ZERO, strides=(ONE,), contig=True)
        _call(el, _rehash, new, el.vec_to_array(self.hashes))
        el.emit(ir.Release(t.slot))
        el.emit(ir.Assign(t.slot, buf))
        el.emit(ir.Assign(t.buf, buf))
        el.emit(ir.Assign(t.length, n))
      el.emit(ir.If(ops.cmp("ge", ops.imul(self.hashes.length, ir.Const(2, I)), t.length), grow, []))
    h = el.tmp(_call(el, _hash, key), "key_hash")
    idx = el.tmp(
      _call(
        el,
        _locate,
        el.vec_to_array(t),
        el.vec_to_array(self.hashes),
        el.vec_to_array(self.ends),
        el.vec_to_array(self.arena),
        key,
        h,
      ),
      "key_slot",
    )
    if insert:
      append = []
      with el.in_block(append):
        el.vec_extend(self.arena, key)
        el.vec_append(self.ends, self.arena.length)
        el.vec_append(self.hashes, h)
        el.emit(ir.Store(t.buf, idx, self.hashes.length))
      el.emit(ir.If(ops.cmp("eq", ir.Load(t.buf, idx), ZERO), append, []))
    return el.tmp(ops.isub(ir.Load(t.buf, idx), ONE), "key_id")

  def sorted_rows(self, el, ids, reverse=False):
    from .local_sets import _call

    arena = el.vec_to_array(self.arena)
    ends = el.vec_to_array(self.ends)
    order = _call(el, _order, ids, arena, ends)
    if reverse:
      order = el.getitem(order, slice(None, None, ir.Const(-1, I)))
    return ByteRows(order, arena, ends)
