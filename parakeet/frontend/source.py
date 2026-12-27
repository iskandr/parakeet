"""Locate and parse the Python source of functions to be compiled."""

from __future__ import annotations

import ast
import inspect
import linecache
import os
import types as pytypes
import weakref
from dataclasses import dataclass

from ..errors import SourceLocation, UnsupportedError

FuncNode = ast.FunctionDef | ast.Lambda


@dataclass(eq=False)
class FunctionSource:
  node: FuncNode
  filename: str
  name: str
  qualname: str = ""
  _outside_loads: dict[ast.AST, frozenset[str]] | None = None
  _load_counts: dict[str, int] | None = None
  _mutated_lists: frozenset[str] | None = None
  _eager_hints: tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]], frozenset[str]] | None = None

  def eager_hints(self) -> tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]], frozenset[str]]:
    """Return ``(multi2_assigns, loop_assigns, multi2_params)``.

    Each assign entry is ``(id(stmt), slot)`` where ``slot == -1`` for a simple ``x = rhs``
    target and ``slot >= 0`` for a tuple-unpack target ``x0, x1 = rhs``. Uses a conservative
    backward dataflow pass over ``self.node`` so delayed arrays guaranteed to be read
    ``>= 2`` times (when expensive) or local arrays read inside an unconditional runtime loop
    materialize on Pass 1 without a restart. Parameters mutated in-place are excluded.
    """
    if self._eager_hints is None:
      self._eager_hints = _analyze_eager_hints(self.node)
    return self._eager_hints

  def mutated_list_names(self) -> frozenset[str]:
    """Local variable names on which list-mutating methods are called."""
    if self._mutated_lists is None:
      names: set[str] = set()
      for n in ast.walk(self.node):
        if (
          isinstance(n, ast.Call)
          and isinstance(n.func, ast.Attribute)
          and n.func.attr in ("append", "extend", "pop", "clear")
          and isinstance(n.func.value, ast.Name)
        ):
          names.add(n.func.value.id)
      self._mutated_lists = frozenset(names)
    return self._mutated_lists

  def location(self, node: ast.AST | None = None) -> SourceLocation:
    node = node if node is not None else self.node
    lineno = getattr(node, "lineno", getattr(self.node, "lineno", 0))
    col = getattr(node, "col_offset", 0)
    end_col = getattr(node, "end_col_offset", None)
    if getattr(node, "end_lineno", lineno) != lineno:
      end_col = None
    return SourceLocation(self.filename, lineno, col, end_col, self.name)

  def loads_outside(self, loop: ast.AST) -> frozenset[str]:
    """Names read anywhere in this function *outside* ``loop``."""
    if self._outside_loads is None:
      self._outside_loads = {}
    cached = self._outside_loads.get(loop)
    if cached is None:
      all_counts = self._load_counts
      if all_counts is None:
        all_counts = {}
        for n in ast.walk(self.node):
          if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            all_counts[n.id] = all_counts.get(n.id, 0) + 1
        self._load_counts = all_counts
      inside_counts: dict[str, int] = {}
      for n in ast.walk(loop):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
          inside_counts[n.id] = inside_counts.get(n.id, 0) + 1
      cached = frozenset(name for name, total in all_counts.items() if total > inside_counts.get(name, 0))
      self._outside_loads[loop] = cached
    return cached


_FunctionIndex = dict[tuple[int, str], list[FuncNode]]

_META_ATTRS = frozenset({"shape", "ndim", "size", "dtype", "itemsize", "nbytes", "strides"})


def _is_runtime_range_call(node: ast.AST) -> bool:
  if not isinstance(node, ast.Call):
    return False
  f = node.func
  if isinstance(f, ast.Name) and f.id in ("range", "prange"):
    return True
  return isinstance(f, ast.Attribute) and f.attr == "prange"


def _collect_store_names(node: ast.AST, out: set[str]) -> None:
  if isinstance(node, ast.Name):
    if isinstance(node.ctx, ast.Store):
      out.add(node.id)
  elif isinstance(node, (ast.Tuple, ast.List)):
    for elt in node.elts:
      _collect_store_names(elt, out)
  elif isinstance(node, ast.Starred):
    _collect_store_names(node.value, out)


def _collect_expr_loads(node: ast.AST, loads: dict[str, int], *, union_branches: bool = False) -> None:
  """Count element-evaluating loads of local names in ``node`` (capped at 3).

  When ``union_branches=False`` (default), only loads guaranteed along every branch are
  counted (for multi-use detection). When ``union_branches=True`` (for loop-body reads),
  both sides of ``IfExp`` and all operands of ``BoolOp`` are included because the
  elaborator evaluates both branches at ``loop_depth > arr.depth``.
  """
  t = type(node)
  if t is ast.Name:
    if isinstance(node.ctx, ast.Load):  # type: ignore[attr-defined]
      k = node.id  # type: ignore[attr-defined]
      prev = loads.get(k, 0)
      if prev < 3:
        loads[k] = prev + 1
    return
  if t is ast.Attribute:
    val = node.value  # type: ignore[attr-defined]
    if type(val) is ast.Name and node.attr in _META_ATTRS:  # type: ignore[attr-defined]
      return
    _collect_expr_loads(val, loads, union_branches=union_branches)
    return
  if t is ast.Call:
    fn = node.func  # type: ignore[attr-defined]
    args = node.args  # type: ignore[attr-defined]
    kws = node.keywords  # type: ignore[attr-defined]
    if type(fn) is ast.Name and fn.id == "len" and len(args) == 1 and not kws and type(args[0]) is ast.Name:
      return
    _collect_expr_loads(fn, loads, union_branches=union_branches)
    for a in args:
      _collect_expr_loads(a, loads, union_branches=union_branches)
    for kw in kws:
      _collect_expr_loads(kw.value, loads, union_branches=union_branches)
    return
  if t is ast.IfExp:
    _collect_expr_loads(node.test, loads, union_branches=union_branches)  # type: ignore[attr-defined]
    if union_branches:
      _collect_expr_loads(node.body, loads, union_branches=True)  # type: ignore[attr-defined]
      _collect_expr_loads(node.orelse, loads, union_branches=True)  # type: ignore[attr-defined]
      return
    bl: dict[str, int] = {}
    ol: dict[str, int] = {}
    _collect_expr_loads(node.body, bl)  # type: ignore[attr-defined]
    _collect_expr_loads(node.orelse, ol)  # type: ignore[attr-defined]
    for k in bl.keys() & ol.keys():
      loads[k] = min(3, loads.get(k, 0) + min(bl[k], ol[k]))
    return
  if t is ast.BoolOp:
    vals = node.values  # type: ignore[attr-defined]
    if union_branches:
      for val in vals:
        _collect_expr_loads(val, loads, union_branches=True)
    elif vals:
      _collect_expr_loads(vals[0], loads)
    return
  if t is ast.Lambda:
    return
  if t is ast.ListComp or t is ast.SetComp or t is ast.DictComp or t is ast.GeneratorExp:
    gens = node.generators  # type: ignore[attr-defined]
    if gens:
      _collect_expr_loads(gens[0].iter, loads, union_branches=union_branches)
    return
  if t is ast.Constant:
    return
  for child in ast.iter_child_nodes(node):
    _collect_expr_loads(child, loads, union_branches=union_branches)


def _collect_loop_body_reads_and_writes(stmts: list[ast.stmt], excluded: set[str]) -> tuple[set[str], set[str]]:
  """Collect names element-read before being written in ``stmts``, plus all names written in ``stmts``."""
  reads: set[str] = set()
  writes: set[str] = set()
  killed = set(excluded)

  def _scan_expr(e: ast.AST) -> None:
    el: dict[str, int] = {}
    _collect_expr_loads(e, el, union_branches=True)
    for k in el:
      if k not in killed:
        reads.add(k)

  def _scan_block(blk: list[ast.stmt], *, unconditional: bool) -> None:
    for st in blk:
      t = type(st)
      if t is ast.FunctionDef or t is ast.AsyncFunctionDef or t is ast.ClassDef:
        writes.add(st.name)  # type: ignore[attr-defined]
        if unconditional:
          killed.add(st.name)  # type: ignore[attr-defined]
        continue
      if t is ast.Assign:
        _scan_expr(st.value)  # type: ignore[attr-defined]
        for tgt in st.targets:  # type: ignore[attr-defined]
          if type(tgt) is not ast.Name:
            _scan_expr(tgt)
          ns: set[str] = set()
          _collect_store_names(tgt, ns)
          writes.update(ns)
          if unconditional:
            killed.update(ns)
      elif t is ast.AnnAssign:
        if st.value is not None:  # type: ignore[attr-defined]
          _scan_expr(st.value)  # type: ignore[attr-defined]
          ns = set()
          _collect_store_names(st.target, ns)  # type: ignore[attr-defined]
          writes.update(ns)
          if unconditional:
            killed.update(ns)
      elif t is ast.AugAssign:
        _scan_expr(st.value)  # type: ignore[attr-defined]
        if type(st.target) is ast.Name:  # type: ignore[attr-defined]
          nm = st.target.id  # type: ignore[attr-defined]
          if nm not in killed:
            reads.add(nm)
          writes.add(nm)
        else:
          _scan_expr(st.target)  # type: ignore[attr-defined]
      elif t is ast.Expr:
        _scan_expr(st.value)  # type: ignore[attr-defined]
      elif t is ast.Return:
        if st.value is not None:  # type: ignore[attr-defined]
          _scan_expr(st.value)  # type: ignore[attr-defined]
      elif t is ast.If:
        _scan_expr(st.test)  # type: ignore[attr-defined]
        _scan_block(st.body, unconditional=False)  # type: ignore[attr-defined]
        _scan_block(st.orelse, unconditional=False)  # type: ignore[attr-defined]
      elif t is ast.For:
        _scan_expr(st.iter)  # type: ignore[attr-defined]
        ns = set()
        _collect_store_names(st.target, ns)  # type: ignore[attr-defined]
        writes.update(ns)
        saved = killed.copy()
        killed.update(ns)
        _scan_block(st.body, unconditional=False)  # type: ignore[attr-defined]
        killed.clear()
        killed.update(saved)
        _scan_block(st.orelse, unconditional=False)  # type: ignore[attr-defined]
      elif t is ast.While:
        _scan_expr(st.test)  # type: ignore[attr-defined]
        _scan_block(st.body, unconditional=False)  # type: ignore[attr-defined]
        _scan_block(st.orelse, unconditional=False)  # type: ignore[attr-defined]
      else:
        for child in ast.iter_child_nodes(st):
          if isinstance(child, ast.expr):
            _scan_expr(child)

  _scan_block(stmts, unconditional=True)
  return reads, writes


def _collect_mutated_bases(node: ast.AST) -> set[str]:
  """Collect variable names mutated in-place via subscript/attribute stores or augassign."""
  mutated: set[str] = set()

  def _root_name(expr: ast.expr) -> str | None:
    while isinstance(expr, (ast.Subscript, ast.Attribute)):
      expr = expr.value
    return expr.id if type(expr) is ast.Name else None

  for sub in ast.walk(node):
    if type(sub) is ast.Assign:
      for tgt in sub.targets:
        if isinstance(tgt, (ast.Subscript, ast.Attribute)):
          if (nm := _root_name(tgt)) is not None:
            mutated.add(nm)
    elif type(sub) is ast.AugAssign:
      if (nm := _root_name(sub.target)) is not None:
        mutated.add(nm)
    elif type(sub) is ast.Delete:
      for tgt in sub.targets:
        if isinstance(tgt, (ast.Subscript, ast.Attribute)):
          if (nm := _root_name(tgt)) is not None:
            mutated.add(nm)
    elif type(sub) is ast.Expr and type(sub.value) is ast.Call:
      # Bare call statements (e.g. np.random.shuffle(x), x.sort()) exist for side effects.
      call = sub.value
      if isinstance(call.func, ast.Attribute) and (nm := _root_name(call.func.value)) is not None:
        mutated.add(nm)
      for a in call.args:
        if (nm := _root_name(a)) is not None:
          mutated.add(nm)
      for kw in call.keywords:
        if (nm := _root_name(kw.value)) is not None:
          mutated.add(nm)
  return mutated


def _analyze_eager_hints(
  fnode: FuncNode,
) -> tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]], frozenset[str]]:
  multi2_assigns: set[tuple[int, int]] = set()
  loop_assigns: set[tuple[int, int]] = set()
  params = set(_arg_names(fnode.args))

  if isinstance(fnode, ast.Lambda):
    loads: dict[str, int] = {}
    _collect_expr_loads(fnode.body, loads)
    return frozenset(), frozenset(), frozenset(p for p in params if loads.get(p, 0) >= 2)

  def _walk_block(
    stmts: list[ast.stmt], after_loads: dict[str, int], after_loops: set[str]
  ) -> tuple[dict[str, int], set[str]]:
    cur_loads = dict(after_loads)
    cur_loops = set(after_loops)
    for st in reversed(stmts):
      t = type(st)
      if t is ast.Return:
        cur_loads.clear()
        cur_loops.clear()
        if st.value is not None:  # type: ignore[attr-defined]
          _collect_expr_loads(st.value, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.Raise:
        cur_loads.clear()
        cur_loops.clear()
        if st.exc is not None:  # type: ignore[attr-defined]
          _collect_expr_loads(st.exc, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.Break or t is ast.Continue:
        cur_loads.clear()
        cur_loops.clear()
      elif t is ast.Assign:
        targets = st.targets  # type: ignore[attr-defined]
        if len(targets) == 1 and type(targets[0]) is ast.Name:
          nm = targets[0].id
          cnt = cur_loads.get(nm, 0)
          if cnt >= 2:
            multi2_assigns.add((id(st), -1))
          if nm in cur_loops:
            loop_assigns.add((id(st), -1))
          cur_loads.pop(nm, None)
          cur_loops.discard(nm)
        elif len(targets) == 1 and type(targets[0]) is ast.Tuple and all(type(e) is ast.Name for e in targets[0].elts):
          for slot, elt in enumerate(targets[0].elts):
            nm = elt.id  # type: ignore[attr-defined]
            cnt = cur_loads.get(nm, 0)
            if cnt >= 2:
              multi2_assigns.add((id(st), slot))
            if nm in cur_loops:
              loop_assigns.add((id(st), slot))
            cur_loads.pop(nm, None)
            cur_loops.discard(nm)
        else:
          written: set[str] = set()
          for tgt in targets:
            _collect_store_names(tgt, written)
            if type(tgt) is not ast.Name:
              _collect_expr_loads(tgt, cur_loads)
          for nm in written:
            cur_loads.pop(nm, None)
            cur_loops.discard(nm)
        _collect_expr_loads(st.value, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.AnnAssign:
        if st.value is not None:  # type: ignore[attr-defined]
          tgt = st.target  # type: ignore[attr-defined]
          if type(tgt) is ast.Name:
            nm = tgt.id
            cnt = cur_loads.get(nm, 0)
            if cnt >= 2:
              multi2_assigns.add((id(st), -1))
            if nm in cur_loops:
              loop_assigns.add((id(st), -1))
            cur_loads.pop(nm, None)
            cur_loops.discard(nm)
          else:
            _collect_expr_loads(tgt, cur_loads)
          _collect_expr_loads(st.value, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.AugAssign:
        tgt = st.target  # type: ignore[attr-defined]
        if type(tgt) is ast.Name:
          nm = tgt.id
          cur_loads[nm] = min(3, cur_loads.get(nm, 0) + 1)
        else:
          _collect_expr_loads(tgt, cur_loads)
        _collect_expr_loads(st.value, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.Expr:
        _collect_expr_loads(st.value, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.If:
        tl, tr = _walk_block(st.body, cur_loads, cur_loops)  # type: ignore[attr-defined]
        el, er = _walk_block(st.orelse, cur_loads, cur_loops)  # type: ignore[attr-defined]
        cur_loads = {k: min(tl[k], el[k]) for k in tl.keys() & el.keys()}
        cur_loops = tr & er
        _collect_expr_loads(st.test, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.For:
        tgt_names: set[str] = set()
        _collect_store_names(st.target, tgt_names)  # type: ignore[attr-defined]
        _walk_block(st.body, {}, set())  # type: ignore[attr-defined]
        if st.orelse:  # type: ignore[attr-defined]
          _walk_block(st.orelse, cur_loads, cur_loops)  # type: ignore[attr-defined]
        body_reads, body_writes = _collect_loop_body_reads_and_writes(st.body, tgt_names)  # type: ignore[attr-defined]
        for nm in body_writes | tgt_names:
          cur_loads.pop(nm, None)
          cur_loops.discard(nm)
        if _is_runtime_range_call(st.iter):  # type: ignore[attr-defined]
          cur_loops.update(body_reads)
        _collect_expr_loads(st.iter, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.While:
        _walk_block(st.body, {}, set())  # type: ignore[attr-defined]
        if st.orelse:  # type: ignore[attr-defined]
          _walk_block(st.orelse, cur_loads, cur_loops)  # type: ignore[attr-defined]
        body_reads, body_writes = _collect_loop_body_reads_and_writes(st.body, set())  # type: ignore[attr-defined]
        for nm in body_writes:
          cur_loads.pop(nm, None)
          cur_loops.discard(nm)
        cur_loops.update(body_reads)
        _collect_expr_loads(st.test, cur_loads)  # type: ignore[attr-defined]
      elif t is ast.FunctionDef or t is ast.AsyncFunctionDef or t is ast.ClassDef:
        cur_loads.pop(st.name, None)  # type: ignore[attr-defined]
        cur_loops.discard(st.name)  # type: ignore[attr-defined]
      else:
        # Conservative fallback for match/with/try/assert/delete: clear guarantees
        cur_loads.clear()
        cur_loops.clear()
    return cur_loads, cur_loops

  entry_loads, _ = _walk_block(fnode.body, {}, set())
  mutated = _collect_mutated_bases(fnode) if params else set()
  multi2_params = frozenset(p for p in params if p not in mutated and entry_loads.get(p, 0) >= 2)
  return frozenset(multi2_assigns), frozenset(loop_assigns), multi2_params


_module_cache: dict[str, tuple[tuple, _FunctionIndex]] = {}
_source_cache: dict[pytypes.CodeType, FunctionSource] = {}


def _index_functions(tree: ast.AST) -> _FunctionIndex:
  """Walk a module once, including nested definitions and same-line lambdas."""
  index: _FunctionIndex = {}
  for node in ast.walk(tree):
    if isinstance(node, ast.FunctionDef):
      key = (_first_line(node), node.name)
    elif isinstance(node, ast.Lambda):
      key = (node.lineno, "<lambda>")
    else:
      continue
    index.setdefault(key, []).append(node)
  return index


def _parse_file(filename: str) -> _FunctionIndex | None:
  lines = linecache.getlines(filename)
  if not lines:
    return None
  try:
    stamp: tuple = (os.stat(filename).st_mtime_ns, len(lines))
  except OSError:
    stamp = (len(lines), hash(lines[0]) if lines else 0)
  hit = _module_cache.get(filename)
  if hit is not None and hit[0] == stamp:
    return hit[1]
  try:
    tree = ast.parse("".join(lines), filename=filename)
  except SyntaxError:
    return None
  index = _index_functions(tree)
  _module_cache[filename] = (stamp, index)
  return index


def _first_line(node: ast.AST) -> int:
  decorators = getattr(node, "decorator_list", [])
  return min([node.lineno] + [d.lineno for d in decorators])  # type: ignore[attr-defined]


def _arg_names(args: ast.arguments) -> tuple[str, ...]:
  names = [a.arg for a in args.posonlyargs + args.args]
  if args.vararg:
    names.append(args.vararg.arg)
  names += [a.arg for a in args.kwonlyargs]
  if args.kwarg:
    names.append(args.kwarg.arg)
  return tuple(names)


def _code_arg_names(code: pytypes.CodeType) -> tuple[str, ...]:
  n = code.co_argcount + code.co_kwonlyargcount
  n += bool(code.co_flags & inspect.CO_VARARGS) + bool(code.co_flags & inspect.CO_VARKEYWORDS)
  names = list(code.co_varnames[:n])
  # co_varnames order: positional, kwonly, *args, **kwargs -> normalise to source order
  pos = names[: code.co_argcount]
  kwonly = names[code.co_argcount : code.co_argcount + code.co_kwonlyargcount]
  rest = names[code.co_argcount + code.co_kwonlyargcount :]
  out = pos
  if code.co_flags & inspect.CO_VARARGS:
    out = out + rest[:1]
    rest = rest[1:]
  return tuple(out + kwonly + rest)


def _find_node(index: _FunctionIndex, code: pytypes.CodeType) -> FuncNode | None:
  candidates = index.get((code.co_firstlineno, code.co_name), [])
  if code.co_name == "<lambda>":
    want_args = _code_arg_names(code)
    candidates = [node for node in candidates if _arg_names(node.args) == want_args]
  if not candidates:
    return None
  if len(candidates) == 1:
    return candidates[0]
  # several lambdas with the same signature on one line: compare bytecode
  for node in candidates:
    try:
      compiled = compile(ast.Expression(node), "<parakeet>", "eval")  # type: ignore[arg-type]
    except (SyntaxError, ValueError):
      continue
    for const in compiled.co_consts:
      if isinstance(const, pytypes.CodeType) and const.co_code == code.co_code:
        if const.co_consts == code.co_consts and const.co_names == code.co_names:
          return node
  # fall back on the columns recorded in the code object: the instructions of
  # a lambda's body lie inside the lambda
  try:
    cols = [p[2] for p in code.co_positions() if p[0] == code.co_firstlineno and p[2]]
  except (AttributeError, TypeError):
    cols = []
  if cols:
    col = min(cols)
    inside = [n for n in candidates if n.col_offset <= col < (getattr(n, "end_col_offset", None) or col + 1)]
    if inside:
      return max(inside, key=lambda n: n.col_offset)
  raise UnsupportedError(
    f"cannot tell apart the lambdas on line {code.co_firstlineno} of {code.co_filename}; "
    "put them on separate lines (or use def)"
  )


def get_source(fn: pytypes.FunctionType) -> FunctionSource:
  """Return the parsed definition of ``fn`` (cached per code object)."""
  code = fn.__code__
  hit = _source_cache.get(code)
  if hit is not None:
    return hit
  name = getattr(fn, "__qualname__", code.co_name)
  if code.co_flags & (inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR):
    raise UnsupportedError(f"{name} is a generator or coroutine; only plain functions can be compiled")
  filename = code.co_filename
  node: FuncNode | None = None
  index = _parse_file(filename)
  if index is not None:
    node = _find_node(index, code)
  if node is None:
    # e.g. the file changed on disk, or the function was built by exec()
    try:
      lines, first = inspect.getsourcelines(fn)
      import textwrap

      snippet = ast.parse(textwrap.dedent("".join(lines)))
      ast.increment_lineno(snippet, first - 1)
      fake = pytypes.CodeType.replace(code, co_firstlineno=first)
      node = _find_node(_index_functions(snippet), fake)
    except (OSError, TypeError, SyntaxError, IndentationError):
      node = None
  if node is None:
    raise UnsupportedError(
      f"cannot find the source code of {name} (defined in {filename!r}); "
      "Parakeet compiles functions from their Python source, so functions built with "
      "exec/eval or defined in an interactive prompt without source cannot be compiled"
    )
  src = FunctionSource(node, filename, fn.__name__, qualname=name)
  _source_cache[code] = src
  return src


class _AssignedNames(ast.NodeVisitor):
  def __init__(self, *, include_field_updates: bool) -> None:
    self.include_field_updates = include_field_updates
    self.names: set[str] = set()

  def visit_Name(self, node: ast.Name) -> None:
    if isinstance(node.ctx, (ast.Store, ast.Del)):
      self.names.add(node.id)

  def visit_Attribute(self, node: ast.Attribute) -> None:
    if self.include_field_updates and isinstance(node.ctx, (ast.Store, ast.Del)):
      cur = node.value
      while isinstance(cur, ast.Attribute):
        cur = cur.value
      if isinstance(cur, ast.Name):
        self.names.add(cur.id)
    self.generic_visit(node)

  def visit_MatchAs(self, node: ast.MatchAs) -> None:
    if node.name is not None:
      self.names.add(node.name)
    self.generic_visit(node)

  def visit_MatchStar(self, node: ast.MatchStar) -> None:
    if node.name is not None:
      self.names.add(node.name)

  def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
    if node.rest is not None:
      self.names.add(node.rest)
    self.generic_visit(node)

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    self.names.add(node.name)  # do not descend: inner scopes bind their own names

  def visit_Lambda(self, node: ast.Lambda) -> None:
    pass

  def _comprehension(self, node) -> None:
    # comprehension targets are local to the comprehension, but walrus targets leak
    for child in ast.walk(node):
      if isinstance(child, ast.NamedExpr) and isinstance(child.target, ast.Name):
        self.names.add(child.target.id)

  visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _comprehension


class _SubscriptAssignedNames(ast.NodeVisitor):
  def __init__(self) -> None:
    self.names: set[str] = set()

  def visit_Subscript(self, node: ast.Subscript) -> None:
    if isinstance(node.ctx, (ast.Store, ast.Del)) and isinstance(node.value, ast.Name):
      self.names.add(node.value.id)
    self.generic_visit(node)

  def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
    pass

  def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
    pass

  def visit_ClassDef(self, node: ast.ClassDef) -> None:
    pass


_sub_assigned_cache: weakref.WeakKeyDictionary[ast.AST, frozenset[str]] = weakref.WeakKeyDictionary()
_stmt_assigned_true: weakref.WeakKeyDictionary[ast.AST, frozenset[str]] = weakref.WeakKeyDictionary()
_stmt_assigned_false: weakref.WeakKeyDictionary[ast.AST, frozenset[str]] = weakref.WeakKeyDictionary()


def _subscript_assigned_one(node: ast.AST) -> frozenset[str]:
  hit = _sub_assigned_cache.get(node)
  if hit is not None:
    return hit
  visitor = _SubscriptAssignedNames()
  visitor.visit(node)
  result = frozenset(visitor.names)
  _sub_assigned_cache[node] = result
  return result


def subscript_assigned_names(nodes: list[ast.stmt] | ast.AST) -> frozenset[str]:
  """Root variable names targeted by ``name[...] = ...``, excluding nested function bodies."""
  if not isinstance(nodes, list):
    return _subscript_assigned_one(nodes)
  if not nodes:
    return frozenset()
  if len(nodes) == 1:
    return _subscript_assigned_one(nodes[0])
  names: set[str] = set()
  for n in nodes:
    names.update(_subscript_assigned_one(n))
  return frozenset(names)


_assigned_cache: dict[tuple[int, bool], tuple[ast.AST, frozenset[str]]] = {}


def _assigned_one(node: ast.AST, *, include_field_updates: bool) -> frozenset[str]:
  cache = _stmt_assigned_true if include_field_updates else _stmt_assigned_false
  hit = cache.get(node)
  if hit is not None:
    return hit
  visitor = _AssignedNames(include_field_updates=include_field_updates)
  visitor.visit(node)
  result = frozenset(visitor.names)
  cache[node] = result
  return result


def assigned_names(
  nodes: list[ast.stmt] | ast.AST, cache_key: ast.AST | None = None, *, include_field_updates: bool = True
) -> frozenset[str]:
  """Names (re)bound by the given statements, excluding nested function bodies."""
  if cache_key is not None:
    hit = _assigned_cache.get((id(cache_key), include_field_updates))
    if hit is not None and hit[0] is cache_key:
      return hit[1]
  if not isinstance(nodes, list):
    result = _assigned_one(nodes, include_field_updates=include_field_updates)
  elif not nodes:
    result = frozenset()
  elif len(nodes) == 1:
    result = _assigned_one(nodes[0], include_field_updates=include_field_updates)
  else:
    names: set[str] = set()
    for n in nodes:
      names.update(_assigned_one(n, include_field_updates=include_field_updates))
    result = frozenset(names)
  if cache_key is not None:
    _assigned_cache[id(cache_key), include_field_updates] = (cache_key, result)
  return result
