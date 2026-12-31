"""Input record and dictionary field access tracking, projection masks, and param compaction.

Tracks which attributes of value records (`@dataclass`, `NamedTuple`, `@par.record`,
`SimpleNamespace`, plain user classes) and which string keys of `dict` arguments
are actually observed during elaboration, then:

1. Canonicalizes unordered `dict` keys (sorted order when a dict is only queried
   by static string key via `d[k]`, `d.get(k, ...)`, or `k in d` and never
   iterated, length-checked, or escaped opaquely).
2. Compacts dead formal parameters out of `ir.Function.params` before SSA
   emission, optimization passes, and native codegen.
3. Builds an immutable `InputMask` used by specialization lookup, the compiled
   MRU fast path, and the cross-process disk cache so calls with different unused
   fields, extra unused dict keys, or reordered dict keys reuse the same
   `Specialization` without recompiling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..syntax import ir
from ..syntax.records import Record, _compute_record_info, record_type

_MISSING = object()
_NO_MATCH = object()


@dataclass(frozen=True, slots=True)
class KeepMask:
  """Keep the entire value unmodified (opaque or scalar/array leaf)."""


KEEP_MASK = KeepMask()


@dataclass(frozen=True, slots=True)
class TupleMask:
  """Match an exact-length plain `tuple` and project each element recursively."""

  items: tuple[MaskNode, ...]


@dataclass(frozen=True, slots=True)
class RecordMask:
  """Match an exact Python record class `cls` and project only accessed fields."""

  cls: type
  fields: tuple[tuple[str, MaskNode], ...]
  present_attrs: tuple[str, ...] = ()
  absent_attrs: tuple[str, ...] = ()
  is_static_schema: bool = True


@dataclass(frozen=True, slots=True)
class DictMask:
  """Match a `dict` by accessed/present/absent string keys in canonical sorted order."""

  fields: tuple[tuple[str, MaskNode], ...]
  present_keys: tuple[str, ...] = ()
  absent_keys: tuple[str, ...] = ()


MaskNode = KeepMask | TupleMask | RecordMask | DictMask


def _is_static_record_cls(cls: type) -> bool:
  info = _compute_record_info(cls)
  return info[0] == "static"


def _extract_node(mask: MaskNode, val: Any) -> Any:
  if mask is KEEP_MASK:
    return val
  if isinstance(mask, TupleMask):
    if type(val) is not tuple or len(val) != len(mask.items):
      return _NO_MATCH
    out = []
    for sub_m, item in zip(mask.items, val):
      pv = _extract_node(sub_m, item)
      if pv is _NO_MATCH:
        return _NO_MATCH
      out.append(pv)
    return tuple(out)
  if isinstance(mask, DictMask):
    if type(val) is not dict:
      return _NO_MATCH
    for k in mask.present_keys:
      if k not in val:
        return _NO_MATCH
    for k in mask.absent_keys:
      if k in val:
        return _NO_MATCH
    out = []
    for k, sub_m in mask.fields:
      if k not in val:
        return _NO_MATCH
      pv = _extract_node(sub_m, val[k])
      if pv is _NO_MATCH:
        return _NO_MATCH
      out.append(pv)
    return tuple(out)
  if isinstance(mask, RecordMask):
    if type(val) is not mask.cls:
      return _NO_MATCH
    if not mask.is_static_schema:
      for a in mask.present_attrs:
        if getattr(val, a, _MISSING) is _MISSING:
          return _NO_MATCH
      for a in mask.absent_attrs:
        if getattr(val, a, _MISSING) is not _MISSING:
          return _NO_MATCH
    out = []
    for fname, sub_m in mask.fields:
      fv = getattr(val, fname, _MISSING)
      if fv is _MISSING:
        return _NO_MATCH
      pv = _extract_node(sub_m, fv)
      if pv is _NO_MATCH:
        return _NO_MATCH
      out.append(pv)
    return tuple(out)
  return _NO_MATCH


@dataclass(frozen=True, slots=True)
class InputMask:
  """Per-argument projection mask describing the live record/dict fields of a specialization."""

  args: tuple[MaskNode, ...]

  @property
  def is_identity(self) -> bool:
    return all(m is KEEP_MASK for m in self.args)

  def extract_values(self, values: Sequence[Any]) -> tuple[Any, ...] | None:
    """Return projected argument tuple for `values`, or `None` if any mask guard fails."""
    if len(values) != len(self.args):
      return None
    out: list[Any] = []
    for m, v in zip(self.args, values):
      pv = _extract_node(m, v)
      if pv is _NO_MATCH:
        return None
      out.append(pv)
    return tuple(out)

  def match_and_project_key(self, raw_arg_keys: tuple) -> tuple[tuple, list[int]] | None:
    """Safely check every mask guard against classified `raw_arg_keys` and project live leaves.

    Returns `(proj_arg_keys, keep_arg_leaves)` on match, or `None` if any structural,
    class, present-key/attr, or absent-key/attr guard fails. Used when raw Python inputs
    went through `sig.classify` adapters (e.g. `pd.DataFrame`, `list[str]`, Arrow, Biotite)
    so `extract_values` could not match pre-adaptation Python types directly.
    """
    from . import signature as sig

    if len(raw_arg_keys) != len(self.args):
      return None

    keep_leaves: list[int] = []

    def _walk(mask: MaskNode, key: tuple, leaf_base: int) -> Any:
      if mask is KEEP_MASK:
        n = sig.count_leaves(key)
        keep_leaves.extend(range(leaf_base, leaf_base + n))
        return key
      if isinstance(mask, TupleMask):
        if key[0] != "t" or len(key) - 1 != len(mask.items):
          return _NO_MATCH
        cur = leaf_base
        out_items = []
        for sub_m, sub_k in zip(mask.items, key[1:]):
          sub_p = _walk(sub_m, sub_k, cur)
          if sub_p is _NO_MATCH:
            return _NO_MATCH
          out_items.append(sub_p)
          cur += sig.count_leaves(sub_k)
        return ("t", *out_items)
      if isinstance(mask, DictMask):
        if key[0] != "rec" or type(key[1]) is not Record or key[1].cls is not dict:
          return _NO_MATCH
        rec: Record = key[1]
        inner_tuple = key[2]
        if inner_tuple[0] != "t" or len(inner_tuple) - 1 != len(rec.names):
          return _NO_MATCH
        field_info: dict[str, tuple[tuple, int]] = {}
        cur = leaf_base
        for fname, fk in zip(rec.names, inner_tuple[1:]):
          field_info[fname] = (fk, cur)
          cur += sig.count_leaves(fk)
        for k in mask.present_keys:
          if k not in field_info:
            return _NO_MATCH
        for k in mask.absent_keys:
          if k in field_info:
            return _NO_MATCH
        out_items = []
        for fname, sub_m in mask.fields:
          info = field_info.get(fname)
          if info is None:
            return _NO_MATCH
          sub_p = _walk(sub_m, info[0], info[1])
          if sub_p is _NO_MATCH:
            return _NO_MATCH
          out_items.append(sub_p)
        return ("t", *out_items)
      if isinstance(mask, RecordMask):
        if key[0] != "rec" or type(key[1]) is not Record or key[1].cls is not mask.cls:
          return _NO_MATCH
        rec = key[1]
        inner_tuple = key[2]
        if inner_tuple[0] != "t" or len(inner_tuple) - 1 != len(rec.names):
          return _NO_MATCH
        field_info = {}
        cur = leaf_base
        for fname, fk in zip(rec.names, inner_tuple[1:]):
          field_info[fname] = (fk, cur)
          cur += sig.count_leaves(fk)
        for a in mask.present_attrs:
          if a not in field_info and not hasattr(mask.cls, a):
            return _NO_MATCH
        for a in mask.absent_attrs:
          if a in field_info or hasattr(mask.cls, a):
            return _NO_MATCH
        out_items = []
        for fname, sub_m in mask.fields:
          info = field_info.get(fname)
          if info is None:
            return _NO_MATCH
          sub_p = _walk(sub_m, info[0], info[1])
          if sub_p is _NO_MATCH:
            return _NO_MATCH
          out_items.append(sub_p)
        return ("t", *out_items)
      return _NO_MATCH

    proj_keys: list[tuple] = []
    pos = 0
    for m, k in zip(self.args, raw_arg_keys):
      pk = _walk(m, k, pos)
      if pk is _NO_MATCH:
        return None
      proj_keys.append(pk)
      pos += sig.count_leaves(k)
    return tuple(proj_keys), keep_leaves

  def project_key_and_leaf_order(self, raw_arg_keys: tuple) -> tuple[tuple, list[int]]:
    """Project `raw_arg_keys` through this mask and return `(proj_arg_keys, keep_arg_leaves)`.

    The resulting `proj_arg_keys` matches `tuple(sig.classify(pv, ...) for pv in extract_values(values))`
    and `keep_arg_leaves` maps each projected leaf slot back to its raw argument leaf index.
    """
    matched = self.match_and_project_key(raw_arg_keys)
    if matched is None:
      raise TypeError("raw_arg_keys does not match InputMask schema")
    return matched


# ---------------------------------------------------------------------------
# Serialization for cross-process specialization disk cache (#870 / #895)
# ---------------------------------------------------------------------------


def serialize_input_mask(mask: InputMask, live_classes: dict[tuple[str, str], type]) -> tuple | None:
  """Serialize `mask` into a marshal-safe tuple, or `None` if a local class is unresolvable."""
  from ..backends.spec_cache import _serialize_record_descriptor

  def _ser(node: MaskNode) -> tuple | None:
    if node is KEEP_MASK:
      return ("k",)
    if isinstance(node, TupleMask):
      items = []
      for it in node.items:
        s = _ser(it)
        if s is None:
          return None
        items.append(s)
      return ("t", tuple(items))
    if isinstance(node, DictMask):
      flds = []
      for fname, sub in node.fields:
        s = _ser(sub)
        if s is None:
          return None
        flds.append((str(fname), s))
      return ("d", tuple(flds), tuple(str(k) for k in node.present_keys), tuple(str(k) for k in node.absent_keys))
    if isinstance(node, RecordMask):
      cls = node.cls
      mod = getattr(cls, "__module__", "") or ""
      qn = getattr(cls, "__qualname__", cls.__name__)
      if cls not in (dict,) and "<locals>" in qn and (mod, qn) not in live_classes:
        return None
      srec = _serialize_record_descriptor(Record(cls, ()))
      if srec is None:
        return None
      flds = []
      for fname, sub in node.fields:
        s = _ser(sub)
        if s is None:
          return None
        flds.append((str(fname), s))
      return (
        "r",
        srec,
        tuple(flds),
        tuple(str(a) for a in node.present_attrs),
        tuple(str(a) for a in node.absent_attrs),
        bool(node.is_static_schema),
      )
    return None

  out = []
  for a in mask.args:
    s = _ser(a)
    if s is None:
      return None
    out.append(s)
  return tuple(out)


def deserialize_input_mask(raw: tuple, live_classes: dict[tuple[str, str], type]) -> InputMask:
  """Reconstruct an `InputMask` from its marshal-safe tuple representation."""
  from ..backends.spec_cache import CorruptCacheEntryError, _deserialize_record_descriptor

  def _des(node: tuple) -> MaskNode:
    tag = node[0]
    if tag == "k":
      return KEEP_MASK
    if tag == "t":
      return TupleMask(tuple(_des(it) for it in node[1]))
    if tag == "d":
      return DictMask(
        fields=tuple((str(k), _des(sub)) for k, sub in node[1]),
        present_keys=tuple(str(k) for k in node[2]),
        absent_keys=tuple(str(k) for k in node[3]),
      )
    if tag == "r":
      rec = _deserialize_record_descriptor(node[1], live_classes)
      return RecordMask(
        cls=rec.cls,
        fields=tuple((str(k), _des(sub)) for k, sub in node[2]),
        present_attrs=tuple(str(a) for a in node[3]),
        absent_attrs=tuple(str(a) for a in node[4]),
        is_static_schema=bool(node[5]),
      )
    raise CorruptCacheEntryError(f"unknown InputMask tag {tag!r}")

  return InputMask(tuple(_des(a) for a in raw))


# ---------------------------------------------------------------------------
# Compile-time access tracker used during Elaborator.run()
# ---------------------------------------------------------------------------


class _AccessNode:
  __slots__ = (
    "kind",
    "cls",
    "is_static_schema",
    "field_names",
    "children_by_name",
    "children_list",
    "field_leaf_ranges",
    "leaf_range",
    "accessed_fields",
    "present_keys",
    "absent_keys",
    "opaque",
  )

  def __init__(
    self,
    kind: str,
    cls: type,
    leaf_range: tuple[int, int],
    *,
    is_static_schema: bool = True,
    field_names: tuple[str, ...] = (),
    children_by_name: dict[str, _AccessNode | None] | None = None,
    children_list: list[_AccessNode | None] | None = None,
    field_leaf_ranges: dict[str, tuple[int, int]] | None = None,
  ):
    self.kind = kind  # "dict" | "rec" | "tuple"
    self.cls = cls
    self.is_static_schema = is_static_schema
    self.field_names = field_names
    self.children_by_name = children_by_name or {}
    self.children_list = children_list or []
    self.field_leaf_ranges = field_leaf_ranges or {}
    self.leaf_range = leaf_range
    self.accessed_fields: set[str] = set()
    self.present_keys: set[str] = set()
    self.absent_keys: set[str] = set()
    self.opaque: bool = False


class InputAccessTracker:
  """Tracks which fields/keys of top-level argument records and dicts are read during elaboration."""

  def __init__(self) -> None:
    self.roots: list[_AccessNode | None] = []
    self.by_id: dict[int, _AccessNode] = {}
    self._keepalive: list[Any] = []

  def register_arg(self, key: tuple, val: Any, leaf_start: int) -> None:
    """Walk an unpacked top-level argument `(key, val)` and register any trackable record/dict nodes."""
    from . import signature as sig

    def _build(k: tuple, v: Any, base: int) -> _AccessNode | None:
      tag = k[0]
      if tag == "rec" and type(k[1]) is Record:
        rec: Record = k[1]
        inner_k = k[2]
        assert inner_k[0] == "t" and len(inner_k) - 1 == len(rec.names)
        kind = "dict" if rec.cls is dict else "rec"
        vals = rec.values(v)
        children_by_name: dict[str, _AccessNode | None] = {}
        field_leaf_ranges: dict[str, tuple[int, int]] = {}
        cur = base
        for fname, fk, fv in zip(rec.names, inner_k[1:], vals):
          n_lf = sig.count_leaves(fk)
          field_leaf_ranges[fname] = (cur, cur + n_lf)
          children_by_name[fname] = _build(fk, fv, cur)
          cur += n_lf
        node = _AccessNode(
          kind,
          rec.cls,
          (base, cur),
          is_static_schema=False if kind == "dict" else _is_static_record_cls(rec.cls),
          field_names=rec.names,
          children_by_name=children_by_name,
          field_leaf_ranges=field_leaf_ranges,
        )
        self.by_id[id(v)] = node
        self._keepalive.append(v)
        return node
      if tag == "t" and type(v) is tuple:
        cur = base
        children: list[_AccessNode | None] = []
        any_tracked = False
        for sub_k, sub_v in zip(k[1:], v):
          n_lf = sig.count_leaves(sub_k)
          ch = _build(sub_k, sub_v, cur)
          if ch is not None:
            any_tracked = True
          children.append(ch)
          cur += n_lf
        if not any_tracked:
          return None
        node = _AccessNode("tuple", tuple, (base, cur), children_list=children)
        self.by_id[id(v)] = node
        self._keepalive.append(v)
        return node
      return None

    self.roots.append(_build(key, val, leaf_start))

  def propagate(self, src: Any, dst: Any) -> None:
    """Propagate provenance across pure structural copies (`bindable` / `snapshot`)."""
    node = self.by_id.get(id(src))
    if node is None:
      return
    self.by_id[id(dst)] = node
    self._keepalive.append(dst)
    if node.kind == "tuple" and isinstance(src, tuple) and isinstance(dst, tuple) and len(src) == len(dst):
      for sv, dv in zip(src, dst):
        if id(sv) in self.by_id:
          self.propagate(sv, dv)
    elif node.kind in ("dict", "rec"):
      rec = record_type(src)
      if rec is not None and type(rec) is Record:
        for sv, dv in zip(rec.values(src), rec.values(dst)):
          if id(sv) in self.by_id:
            self.propagate(sv, dv)

  def note_field_read(self, obj: Any, name: str) -> None:
    node = self.by_id.get(id(obj))
    if node is not None and node.kind in ("dict", "rec"):
      node.accessed_fields.add(name)

  def note_all_fields_read(self, obj: Any) -> None:
    node = self.by_id.get(id(obj))
    if node is not None and node.kind in ("dict", "rec"):
      node.accessed_fields.update(node.field_names)

  def note_key_present(self, obj: Any, name: str) -> None:
    node = self.by_id.get(id(obj))
    if node is not None and node.kind in ("dict", "rec"):
      node.present_keys.add(name)

  def note_key_absent(self, obj: Any, name: str) -> None:
    node = self.by_id.get(id(obj))
    if node is not None and node.kind in ("dict", "rec"):
      node.absent_keys.add(name)

  def mark_opaque(self, obj: Any) -> None:
    """Conservatively mark `obj` and any tracked nested records/dicts inside it as opaque."""
    node = self.by_id.get(id(obj))
    if node is not None:
      self._mark_node_opaque(node)
      return
    if isinstance(obj, tuple):
      for item in obj:
        if id(item) in self.by_id or isinstance(item, (tuple, dict)) or record_type(item) is not None:
          self.mark_opaque(item)
      return
    rec = record_type(obj)
    if rec is not None:
      for val in rec.values(obj):
        if id(val) in self.by_id or isinstance(val, (tuple, dict)) or record_type(val) is not None:
          self.mark_opaque(val)

  @classmethod
  def _mark_node_opaque(cls, node: _AccessNode) -> None:
    if node.opaque:
      return
    node.opaque = True
    for ch in node.children_by_name.values():
      if ch is not None:
        cls._mark_node_opaque(ch)
    for ch in node.children_list:
      if ch is not None:
        cls._mark_node_opaque(ch)

  def finalize(self, used_arg_leaves: set[int]) -> InputMask:
    """Cross-check tracked accesses against actual IR leaf usage and build an `InputMask`."""

    def _safety_check(node: _AccessNode | None) -> None:
      if node is None or node.opaque:
        return
      if node.kind == "tuple":
        for ch in node.children_list:
          _safety_check(ch)
        return
      # If ANY unaccessed field actually has a live IR leaf, conservatively mark this node opaque!
      for fname, (l0, l1) in node.field_leaf_ranges.items():
        if fname not in node.accessed_fields:
          if any(li in used_arg_leaves for li in range(l0, l1)):
            self._mark_node_opaque(node)
            return
      for fname in node.accessed_fields:
        ch = node.children_by_name.get(fname)
        if ch is not None:
          _safety_check(ch)

    for r in self.roots:
      _safety_check(r)

    def _to_mask(node: _AccessNode | None) -> MaskNode:
      if node is None or node.opaque:
        return KEEP_MASK
      if node.kind == "tuple":
        items = tuple(_to_mask(ch) for ch in node.children_list)
        if all(it is KEEP_MASK for it in items):
          return KEEP_MASK
        return TupleMask(items)
      if node.kind == "dict":
        # Always emit DictMask for non-opaque dicts: canonicalizes key order AND prunes extra keys!
        live_names = sorted(k for k in node.accessed_fields if k in node.field_leaf_ranges)
        fields = tuple((k, _to_mask(node.children_by_name.get(k))) for k in live_names)
        live_set = set(live_names)
        present = tuple(sorted(k for k in node.present_keys if k not in live_set))
        absent = tuple(sorted(node.absent_keys))
        return DictMask(fields=fields, present_keys=present, absent_keys=absent)
      if node.kind == "rec":
        live_names = sorted(k for k in node.accessed_fields if k in node.field_leaf_ranges)
        fields = tuple((k, _to_mask(node.children_by_name.get(k))) for k in live_names)
        all_fields_live = len(live_names) == len(node.field_names)
        any_child_masked = any(sub is not KEEP_MASK for _, sub in fields)
        # If every field of a plain record is live and no child is masked (and no extra absent/present guards),
        # keep KEEP_MASK so zero extra dispatch overhead is added for ordinary fully-used records.
        if all_fields_live and not any_child_masked and not node.absent_keys and node.is_static_schema:
          return KEEP_MASK
        live_set = set(live_names)
        present = tuple(sorted(k for k in node.present_keys if k not in live_set))
        absent = tuple(sorted(node.absent_keys))
        return RecordMask(
          cls=node.cls,
          fields=fields,
          present_attrs=present,
          absent_attrs=absent,
          is_static_schema=node.is_static_schema,
        )
      return KEEP_MASK

    return InputMask(tuple(_to_mask(r) for r in self.roots))


# ---------------------------------------------------------------------------
# Entry-block pure DCE & IR parameter compaction
# ---------------------------------------------------------------------------


def _collect_var_uids_in_expr(e: Any, out: set[int]) -> None:
  if isinstance(e, ir.Expr):
    for node in ir.walk_expr(e):
      if isinstance(node, ir.Var):
        out.add(node.uid)
  elif isinstance(e, (tuple, list)):
    for item in e:
      _collect_var_uids_in_expr(item, out)


def _collect_used_var_uids(
  stmts: Sequence[ir.Stmt],
  results: Sequence[Any],
  subfunctions: Sequence[ir.Function],
) -> set[int]:
  used: set[int] = set()
  for s in ir.walk_stmts(stmts):
    for e in ir.stmt_exprs(s):
      _collect_var_uids_in_expr(e, used)
    if isinstance(s, ir.Store):
      if isinstance(s.buf, ir.Var):
        used.add(s.buf.uid)
    elif isinstance(s, ir.Incref):
      if isinstance(s.buf, ir.Var):
        used.add(s.buf.uid)
    elif isinstance(s, ir.IndexScatter):
      for u in s.updates:
        if isinstance(u.buf, ir.Var):
          used.add(u.buf.uid)
    elif isinstance(s, ir.IndexFilter):
      used.add(s.out.uid)
    elif isinstance(s, ir.IndexExpand):
      used.add(s.offsets.uid)
      for buf, _val in s.values:
        used.add(buf.uid)
  for r in results:
    if isinstance(r, ir.ArrayResult):
      _collect_var_uids_in_expr(r.buf, used)
      _collect_var_uids_in_expr(r.offset, used)
      _collect_var_uids_in_expr(r.shape, used)
      _collect_var_uids_in_expr(r.strides, used)
    else:
      _collect_var_uids_in_expr(r, used)
  for sub in subfunctions:
    used.update(_collect_used_var_uids(sub.body, sub.results, sub.subfunctions))
  return used


def prune_dead_entry_stmts(
  entry_block: list[ir.Stmt],
  body_block: list[ir.Stmt],
  results: list[Any],
  subfunctions: list[ir.Function],
) -> tuple[list[ir.Stmt], set[int]]:
  """Backward-DCE dead pure `Assign` statements (e.g. `c_strides` of dead array params)
  from `entry_block` and return `(kept_entry, all_referenced_var_uids)`."""
  needed = _collect_used_var_uids(body_block, results, subfunctions)
  if not entry_block:
    return [], needed
  kept_rev: list[ir.Stmt] = []
  for s in reversed(entry_block):
    if isinstance(s, ir.Assign) and not isinstance(s.var.type, ir.BufType):
      if s.var.uid not in needed:
        continue
      kept_rev.append(s)
      _collect_var_uids_in_expr(s.value, needed)
    else:
      kept_rev.append(s)
      for e in ir.stmt_exprs(s):
        _collect_var_uids_in_expr(e, needed)
  kept_rev.reverse()
  return kept_rev, needed


def param_var_uids(param: ir.Var | ir.ArrayParam) -> tuple[int, ...]:
  if isinstance(param, ir.ArrayParam):
    uids = [param.buf.uid, param.offset.uid, *(v.uid for v in param.shape)]
    if param.strides is not None:
      uids.extend(v.uid for v in param.strides)
    return tuple(uids)
  return (param.uid,)


def remap_dim_facts(dim_facts: dict[int, tuple], old_to_new_leaf: dict[int, int]) -> dict[int, tuple]:
  """Remap `(leaf_idx, axis, DimInfo)` entries in `dim_facts` after compacting arg leaves."""
  out: dict[int, tuple] = {}
  for uid, entry in dim_facts.items():
    if len(entry) == 2:
      info, guards = entry
      new_guards = []
      ok = True
      for g in guards:
        if len(g) == 3 and g[0] in old_to_new_leaf:
          new_guards.append((old_to_new_leaf[g[0]], g[1], g[2]))
        else:
          ok = False
          break
      if ok:
        out[uid] = (info, tuple(new_guards))
    elif len(entry) == 3 and entry[0] in old_to_new_leaf:
      out[uid] = (old_to_new_leaf[entry[0]], entry[1], entry[2])
  return out


def remap_static_leaves(static: frozenset, old_to_new_leaf: dict[int, int]) -> frozenset:
  """Remap static leaf indices (`int` or `(leaf_idx, axis)`) after compacting arg leaves."""
  out = set()
  for entry in static:
    if isinstance(entry, int):
      if entry in old_to_new_leaf:
        out.add(old_to_new_leaf[entry])
    elif isinstance(entry, tuple) and len(entry) == 2:
      if entry[0] in old_to_new_leaf:
        out.add((old_to_new_leaf[entry[0]], entry[1]))
  return frozenset(out)


__all__ = [
  "KEEP_MASK",
  "DictMask",
  "InputAccessTracker",
  "InputMask",
  "KeepMask",
  "MaskNode",
  "RecordMask",
  "TupleMask",
  "deserialize_input_mask",
  "param_var_uids",
  "prune_dead_entry_stmts",
  "remap_dim_facts",
  "remap_static_leaves",
  "serialize_input_mask",
]
