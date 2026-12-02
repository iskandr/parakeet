"""Elaborate static column expressions in a lexical environment of columns and explicit locals."""

import ast
import functools
import io
import tokenize

import numpy as np

from .. import prims
from ..encoded import EncodedArray, _encoded_in_ragged, _ragged_in_ragged, _ragged_matches
from ..errors import StaticValueError, TypeInferenceError, UnsupportedError
from ..ndtypes import Bool
from ..ragged import RaggedArray
from ..syntax import ops
from ..syntax.ir import Const, Expr
from ..syntax.values import ArrayVal, ListVal
from .core import register

_MATH_ARITY = {
  "abs": 1,
  "sqrt": 1,
  "exp": 1,
  "log": 1,
  "minimum": 2,
  "maximum": 2,
  "where": 3,
}

_UFUNC_NAMES = {
  "abs": "abs",
  "sqrt": "sqrt",
  "exp": "exp",
  "log": "log",
  "minimum": "min",
  "maximum": "max",
}


def _tokens(expr):
  tokens = list(tokenize.generate_tokens(io.StringIO(expr).readline))
  names = {t.string for t in tokens if t.type == tokenize.NAME}
  locals_ = {}
  output = []
  it = iter(tokens)
  for t in it:
    if t.type == tokenize.OP and t.string == "@":
      name = next(it)
      if name.type != tokenize.NAME:
        raise UnsupportedError("expected a local variable name after @")
      alias = "_local_" + name.string
      while alias in names or alias in locals_:
        alias = "_" + alias
      locals_[alias] = name.string
      output.append((tokenize.NAME, alias))
    elif t.type == tokenize.OP and t.string in ("&", "|"):
      # pandas gives these operators the precedence of 'and' and 'or'.
      output.append((tokenize.NAME, "and" if t.string == "&" else "or"))
    else:
      output.append((t.type, t.string))
  return tokenize.untokenize(output), locals_, names


class _VectorExpression(ast.NodeTransformer):
  """Limit the grammar to pure expressions before expanding elementwise comparisons."""

  def __init__(self, reserved):
    self.reserved = set(reserved)
    self.helpers = {}
    self._key_to_alias = {}

  def _helper(self, key: str) -> str:
    if key in self._key_to_alias:
      return self._key_to_alias[key]
    alias = f"_expr_{key.lstrip('_')}"
    while alias in self.reserved or alias in self.helpers:
      alias = "_" + alias
    self.helpers[alias] = key
    self._key_to_alias[key] = alias
    return alias

  def generic_visit(self, node):
    if not isinstance(
      node,
      (
        ast.BinOp,
        ast.UnaryOp,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.FloorDiv,
        ast.Mod,
        ast.Pow,
        ast.USub,
        ast.UAdd,
        ast.Invert,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
      ),
    ):
      raise UnsupportedError(f"unsupported column expression syntax: {type(node).__name__}")
    return super().generic_visit(node)

  def visit_Call(self, node):
    if not isinstance(node.func, ast.Name):
      raise UnsupportedError(f"unsupported column expression syntax: {type(node.func).__name__}")
    name = node.func.id
    if name not in _MATH_ARITY:
      raise UnsupportedError(f"unsupported column expression syntax: call to {name!r}")
    if node.keywords:
      raise UnsupportedError(f"unsupported column expression syntax: keyword arguments in {name}()")
    arity = _MATH_ARITY[name]
    if len(node.args) != arity:
      raise UnsupportedError(f"{name}() expects {arity} argument(s), got {len(node.args)}")
    alias = self._helper(name)
    return ast.Call(ast.Name(alias, ast.Load()), [self.visit(arg) for arg in node.args], [])

  def visit_BoolOp(self, node):
    combine = ast.BitAnd if isinstance(node.op, ast.And) else ast.BitOr
    result, *rest = map(self.visit, node.values)
    for term in rest:
      result = ast.BinOp(result, combine(), term)
    return result

  def visit_Compare(self, node):
    left = self.visit(node.left)
    parts = []
    for op, right in zip(node.ops, node.comparators, strict=True):
      if isinstance(op, (ast.In, ast.NotIn)):
        if isinstance(right, (ast.List, ast.Tuple, ast.Set)):
          rhs = ast.Tuple([self.visit(elt) for elt in right.elts], ast.Load())
        else:
          rhs = self.visit(right)
        alias = self._helper("_in" if isinstance(op, ast.In) else "_not_in")
        parts.append(ast.Call(ast.Name(alias, ast.Load()), [left, rhs], []))
        left = rhs
      else:
        right = self.visit(right)
        parts.append(ast.Compare(left, [self.visit(op)], [right]))
        left = right
    result, *rest = parts
    for term in rest:
      result = ast.BinOp(result, ast.BitAnd(), term)
    return result

  def visit_UnaryOp(self, node):
    if isinstance(node.op, ast.Not):
      return ast.UnaryOp(ast.Invert(), self.visit(node.operand))
    return self.generic_visit(node)


def _bool_fill(el, raw, fill: bool, masked_type):
  if isinstance(raw, masked_type):
    n = el.call(len, [raw.valid])
    return el.call(np.ones if fill else np.zeros, [n, el.type_val(Bool)])
  if isinstance(raw, (ArrayVal, RaggedArray, EncodedArray)):
    n = el.call(len, [raw])
    return el.call(np.ones if fill else np.zeros, [n, el.type_val(Bool)])
  return Const(fill, Bool)


def _bitor(el, a, b):
  if isinstance(a, ArrayVal) or isinstance(b, ArrayVal):
    return el.apply_ufunc(prims.UFUNCS["bitor"], [a, b])
  return ops.lor(el.truth(a), el.truth(b))


def _invert_bool(el, x):
  if isinstance(x, ArrayVal):
    return el.apply_ufunc(prims.UFUNCS["invert"], [x])
  return ops.lnot(el.truth(x))


def _is_missing(el, raw, masked_type):
  if isinstance(raw, masked_type):
    missing = _invert_bool(el, raw.valid)
    if isinstance(raw.data, ArrayVal) and raw.data.elt.kind == "f":
      return _bitor(el, missing, el.apply_ufunc(prims.UFUNCS["isnan"], [raw.data]))
    return missing
  if isinstance(raw, EncodedArray):
    return el.call(el.getattr(raw, "isna"), [])
  if isinstance(raw, ArrayVal) and raw.elt.kind == "f":
    return el.apply_ufunc(prims.UFUNCS["isnan"], [raw])
  return _bool_fill(el, raw, False, masked_type)


def _match_item(el, base, elem, masked_type):
  if isinstance(base, RaggedArray):
    if isinstance(elem, (str, bytes)):
      return el.call(el.lift(_ragged_matches), [base, elem])
    return _bool_fill(el, base, False, masked_type)
  if isinstance(base, EncodedArray):
    return el.compare(ast.Eq(), base, elem)
  if isinstance(base, ArrayVal):
    if isinstance(elem, (str, bytes)):
      return _bool_fill(el, base, False, masked_type)
    return el.compare(ast.Eq(), base, elem)
  return el.compare(ast.Eq(), base, elem)


def _build_helpers(series_type, masked_type):
  def _unwrap(val):
    if isinstance(val, series_type):
      return val.values, val
    return val, None

  def _rewrap(res, *templates):
    for tmpl in templates:
      if tmpl is not None:
        return series_type(res, "", tmpl.index)
    return res

  def _make_unary(name: str):
    uf = prims.UFUNCS[_UFUNC_NAMES[name]]

    def marker(x):  # pragma: no cover - compile-time helper token
      raise AssertionError(f"internal table expression helper {name}")

    @register(marker, name=name)
    def impl(el, x):
      raw, tmpl = _unwrap(x)
      if isinstance(raw, masked_type):
        data = el.apply_ufunc(uf, [raw.data])
        res = masked_type(data, raw.valid)
      else:
        res = el.apply_ufunc(uf, [raw], python=(name == "abs" and not isinstance(raw, ArrayVal)))
      return _rewrap(res, tmpl)

    return marker

  def _make_binary(name: str):
    uf = prims.UFUNCS[_UFUNC_NAMES[name]]

    def marker(a, b):  # pragma: no cover - compile-time helper token
      raise AssertionError(f"internal table expression helper {name}")

    @register(marker, name=name)
    def impl(el, a, b):
      ra, ta = _unwrap(a)
      rb, tb = _unwrap(b)
      ma = isinstance(ra, masked_type)
      mb = isinstance(rb, masked_type)
      if ma and mb:
        data = el.apply_ufunc(uf, [ra.data, rb.data])
        valid = el.apply_ufunc(prims.UFUNCS["bitand"], [ra.valid, rb.valid])
        res = masked_type(data, valid)
      elif ma:
        res = masked_type(el.apply_ufunc(uf, [ra.data, rb]), ra.valid)
      elif mb:
        res = masked_type(el.apply_ufunc(uf, [ra, rb.data]), rb.valid)
      else:
        res = el.apply_ufunc(uf, [ra, rb])
      return _rewrap(res, ta, tb)

    return marker

  def where_marker(cond, x, y):  # pragma: no cover - compile-time helper token
    raise AssertionError("internal table expression helper where")

  @register(where_marker, name="where")
  def where_impl(el, cond, x, y):
    rc, tc = _unwrap(cond)
    rx, tx = _unwrap(x)
    ry, ty = _unwrap(y)
    if isinstance(rc, masked_type):
      rc = el.apply_ufunc(prims.UFUNCS["bitand"], [rc.data, rc.valid])
    mx_masked = isinstance(rx, masked_type)
    my_masked = isinstance(ry, masked_type)
    if mx_masked or my_masked:
      dx, mx = (rx.data, rx.valid) if mx_masked else (rx, Const(True, Bool))
      dy, my = (ry.data, ry.valid) if my_masked else (ry, Const(True, Bool))
      res = masked_type(el.call(np.where, [rc, dx, dy]), el.call(np.where, [rc, mx, my]))
    else:
      res = el.call(np.where, [rc, rx, ry])
    return _rewrap(res, tc, tx, ty)

  def _make_membership(negate: bool):
    op_name = "not in" if negate else "in"

    def marker(lhs, rhs):  # pragma: no cover - compile-time helper token
      raise AssertionError(f"internal table expression helper {op_name}")

    @register(marker, name=op_name)
    def impl(el, lhs, rhs):
      raw, tmpl = _unwrap(lhs)
      if isinstance(rhs, series_type):
        rhs = rhs.values
      if isinstance(rhs, (tuple, ListVal, list, set, frozenset)):
        if isinstance(rhs, ListVal):
          items = list(rhs.items)
        elif isinstance(rhs, tuple):
          items = list(rhs)
        elif isinstance(rhs, (set, frozenset)):
          items = [el.lift(v) for v in sorted(rhs, key=lambda x: (type(x).__name__, str(x)))]
        else:
          items = [v if isinstance(v, (Expr, Const)) else el.lift(v) for v in rhs]
        for item in items:
          if item is not None and not isinstance(item, (str, bytes, Const, Expr)):
            raise el.error(
              UnsupportedError,
              f"membership test elements must be scalars or strings, got {type(item).__name__}",
            )
        if not items:
          return _rewrap(_bool_fill(el, raw, negate, masked_type), tmpl)
        has_none = any(item is None for item in items)
        values = [item for item in items if item is not None]
        base = raw.data if isinstance(raw, masked_type) else raw
        hits = None
        for elem in values:
          term = _match_item(el, base, elem, masked_type)
          hits = term if hits is None else _bitor(el, hits, term)
        if isinstance(raw, masked_type) and hits is not None:
          hits = el.apply_ufunc(prims.UFUNCS["bitand"], [hits, raw.valid])
        if has_none:
          missing = _is_missing(el, raw, masked_type)
          hits = missing if hits is None else _bitor(el, hits, missing)
        if negate:
          hits = _invert_bool(el, hits)
        return _rewrap(hits, tmpl)
      if isinstance(rhs, ArrayVal):
        if rhs.rank != 1:
          raise el.error(UnsupportedError, "membership test target must be a 1-D sequence or set")
        if isinstance(rhs.shape[0], Const) and rhs.shape[0].value == 0:
          return _rewrap(_bool_fill(el, raw, negate, masked_type), tmpl)
        if isinstance(raw, RaggedArray) or (isinstance(raw, masked_type) and isinstance(raw.data, RaggedArray)):
          return _rewrap(_bool_fill(el, raw, negate, masked_type), tmpl)
        target_series = lhs if isinstance(lhs, series_type) else series_type(raw, "", None)
        hits = el.call(el.getattr(target_series, "isin"), [rhs]).values
        if negate:
          hits = _invert_bool(el, hits)
        return _rewrap(hits, tmpl)
      if isinstance(rhs, RaggedArray):
        if isinstance(raw, RaggedArray):
          hits = el.call(el.lift(_ragged_in_ragged), [raw, rhs])
        elif isinstance(raw, masked_type) and isinstance(raw.data, RaggedArray):
          hits = el.apply_ufunc(
            prims.UFUNCS["bitand"], [el.call(el.lift(_ragged_in_ragged), [raw.data, rhs]), raw.valid]
          )
        elif isinstance(raw, EncodedArray):
          hits = el.call(el.lift(_encoded_in_ragged), [raw, rhs])
        else:
          hits = _bool_fill(el, raw, False, masked_type)
        if negate:
          hits = _invert_bool(el, hits)
        return _rewrap(hits, tmpl)
      raise el.error(UnsupportedError, "membership test requires a static sequence, set, or 1-D array")

    return marker

  return {
    "abs": _make_unary("abs"),
    "sqrt": _make_unary("sqrt"),
    "exp": _make_unary("exp"),
    "log": _make_unary("log"),
    "minimum": _make_binary("minimum"),
    "maximum": _make_binary("maximum"),
    "where": where_marker,
    "_in": _make_membership(False),
    "_not_in": _make_membership(True),
  }


@functools.lru_cache(maxsize=256)
def _parse_expression(expr: str, assignment: bool, column_names: tuple[str, ...]):
  """Parse and transform a static expression once so AST node identities persist across restarts."""
  try:
    source, locals_, names = _tokens(expr)
    (statement,) = ast.parse(source.strip()).body
  except (SyntaxError, tokenize.TokenError, ValueError, StopIteration) as exc:
    raise UnsupportedError("expected one column expression") from exc
  name = None
  if (
    assignment
    and isinstance(statement, ast.Assign)
    and len(statement.targets) == 1
    and isinstance(statement.targets[0], ast.Name)
  ):
    name = statement.targets[0].id
    if name in locals_:
      raise UnsupportedError("column expressions cannot assign to a caller variable")
  elif not isinstance(statement, ast.Expr):
    raise UnsupportedError("expected a column expression")
  transformer = _VectorExpression(names | set(locals_) | set(column_names))
  body = ast.fix_missing_locations(transformer.visit(statement.value))
  referenced = tuple(dict.fromkeys(n.id for n in ast.walk(body) if isinstance(n, ast.Name)))
  return name, body, locals_, transformer.helpers, referenced


def _expression(el, frame, expr, assignment, helpers):
  if not isinstance(expr, str):
    raise el.error(StaticValueError, "column expression must be a compile-time string")
  columns = el.getattr(frame, "columns")
  try:
    name, body, locals_, helper_map, referenced = _parse_expression(expr, assignment, tuple(columns))
  except UnsupportedError as exc:
    raise el.error(UnsupportedError, str(exc)) from exc
  bindings = {}
  for key in referenced:
    if key in helper_map:
      bindings[key] = helpers[helper_map[key]]
    elif key in locals_:
      bindings[key] = el.load_name(locals_[key])
    elif key in columns:
      bindings[key] = el.subscript(frame, key)
    else:
      raise el.error(TypeInferenceError, f"unknown column {key!r} in expression")
  # The original caller frame supplies locations and explicit @locals. Publish column
  # bindings only for the lifetime of this pure expression.
  previous = el.frame.env
  el.frame.env = {**previous, **bindings}
  try:
    value = el.eval(body)
  finally:
    el.frame.env = previous
  return value if name is None else el.call(el.getattr(frame, "_pk_setitem"), [name, value])


def register_expressions(frame_type, series_type, masked_type):
  helpers = _build_helpers(series_type, masked_type)

  @register(frame_type.eval)
  def eval_columns(el, self, expr):
    return _expression(el, self, expr, assignment=True, helpers=helpers)

  @register(frame_type.query)
  def query_columns(el, self, expr):
    mask = _expression(el, self, expr, assignment=False, helpers=helpers)
    data = mask.values if isinstance(mask, series_type) else mask
    if isinstance(data, masked_type):
      data = data.data
    if not isinstance(data, ArrayVal) or data.elt is not Bool or data.rank != 1:
      raise el.error(UnsupportedError, "query requires a one-dimensional boolean row mask")
    return el.subscript(self, mask)
